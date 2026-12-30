import logging
from dataclasses import dataclass

import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader

from danya.config import (
    ACCURACY_PERCENT_SCALE,
    BEST_CHECKPOINT_NAME,
    LATEST_CHECKPOINT_NAME,
    LEARNING_RATE,
    LOGGING_INTERVAL,
    OUTCOME_SCALE,
    TOP_K_ACCURACY,
    VALUE_LOSS_WEIGHT,
    WEIGHT_DECAY,
)
from danya.training.engine.checkpoint import LCheckpoint, LTrainingState

# Batch of board inputs, move targets, and game outcome targets.
LBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

# Combined, policy, and value losses, followed by policy logits.
LLosses = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class LEpochBatch:
    """Store model outputs, targets, and losses for a single batch."""

    loss: torch.Tensor
    policy_loss: torch.Tensor
    value_loss: torch.Tensor
    policy_outputs: torch.Tensor
    move_targets: torch.Tensor
    batch_size: int


@dataclass
class LEpochAccumulator:
    """Accumulate weighted losses and policy accuracies for an epoch."""

    total_examples: int
    total_loss: torch.Tensor
    total_policy_loss: torch.Tensor
    total_value_loss: torch.Tensor
    top1_correct: torch.Tensor
    top3_correct: torch.Tensor

    @classmethod
    def create(cls, device: torch.device) -> LEpochAccumulator:
        """Create an empty accumulator on the specified device."""

        return cls(
            0,
            torch.zeros(1, device=device),
            torch.zeros(1, device=device),
            torch.zeros(1, device=device),
            torch.zeros(1, device=device, dtype=torch.long),
            torch.zeros(1, device=device, dtype=torch.long)
        )

    def update(self, epoch_batch: LEpochBatch) -> None:
        """Update epoch totals and top-k accuracy counters."""

        self.total_loss += epoch_batch.loss.detach() * epoch_batch.batch_size
        self.total_policy_loss += epoch_batch.policy_loss.detach() * epoch_batch.batch_size
        self.total_value_loss += epoch_batch.value_loss.detach() * epoch_batch.batch_size
        self.total_examples += epoch_batch.batch_size

        top3_predictions = epoch_batch.policy_outputs.topk(TOP_K_ACCURACY, dim=1).indices
        matches = top3_predictions.eq(epoch_batch.move_targets.unsqueeze(1))
        self.top1_correct += matches[:, :1].sum()
        self.top3_correct += matches.sum()


@dataclass(frozen=True)
class LEpochMetrics:
    """Store loss and accuracy metrics for a training or validation epoch."""

    loss: float
    policy_loss: float
    value_loss: float
    top1_accuracy: float
    top3_accuracy: float

    @classmethod
    def from_accumulator(cls, accumulator: LEpochAccumulator) -> LEpochMetrics:
        """Calculate epoch metrics from accumulated batch statistics."""

        if accumulator.total_examples == 0:
            raise ValueError("Cannot calculate metrics for an empty epoch.")

        return cls(
            (accumulator.total_loss / accumulator.total_examples).item(),
            (accumulator.total_policy_loss / accumulator.total_examples).item(),
            (accumulator.total_value_loss / accumulator.total_examples).item(),
            ACCURACY_PERCENT_SCALE * accumulator.top1_correct.item() / accumulator.total_examples,
            ACCURACY_PERCENT_SCALE * accumulator.top3_correct.item() / accumulator.total_examples
        )


logger = logging.getLogger(__name__)


class LTrainer:
    """Train and evaluate a model using training and validation data."""

    def __init__(self, model: nn.Module, training_loader: DataLoader, validation_loader: DataLoader) -> None:
        """Initialize the trainer with a model, data loaders, and optimization components."""

        self.model = model
        self.training_loader = training_loader
        self.validation_loader = validation_loader

        self.policy_criterion = nn.CrossEntropyLoss()
        self.value_criterion = nn.MSELoss()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )
        self.scaler = GradScaler("cuda", enabled=self.device.type == "cuda")

        self.model.to(self.device)

    def _move_batch(self, batch: LBatch) -> LBatch:
        """Move a training batch to the trainer device."""

        inputs, move_targets, outcome_targets = batch

        inputs = inputs.to(self.device, torch.float32, True)
        move_targets = move_targets.to(self.device, torch.long, True)
        outcome_targets = outcome_targets.to(self.device, torch.float32, True)
        inputs[:, 65].div_(OUTCOME_SCALE)
        outcome_targets.div_(OUTCOME_SCALE)

        return inputs, move_targets, outcome_targets

    def _calculate_losses(self, batch: LBatch) -> LLosses:
        """Run the model and calculate combined, policy, and value losses."""

        inputs, move_targets, outcome_targets = batch

        with torch.amp.autocast("cuda", torch.float16, enabled=self.device.type == "cuda"):
            policy_outputs, value_outputs = self.model(inputs)
            policy_loss = self.policy_criterion(policy_outputs, move_targets)
            value_loss = self.value_criterion(value_outputs, outcome_targets)
            loss = policy_loss + VALUE_LOSS_WEIGHT * value_loss

        return loss, policy_loss, value_loss, policy_outputs

    def train(self, epochs: int, state: LTrainingState | None = None) -> LTrainingState:
        """
        Train the model for the specified number of epochs.

        Args:
            epochs: Number of additional epochs to train.
            state: Training state to resume from, or None to start fresh.

        Returns:
            Updated training state containing the latest epoch and metrics history.
        """

        if state is None:
            state = LTrainingState()

        final_epoch = state.last_epoch + epochs
        for epoch in range(state.last_epoch + 1, final_epoch + 1):
            logger.info("Epoch %d/%d", epoch + 1, final_epoch + 1)

            training_metrics = self._train_epoch()
            validation_metrics = self._validate_epoch()

            state.training_losses.append(training_metrics.loss)
            state.validation_losses.append(validation_metrics.loss)
            state.last_epoch = epoch

            logger.info(
                "Epoch %d complete | "
                "Training: loss=%.6f, policy=%.6f, value=%.6f, top-1=%.2f%%, top-3=%.2f%% | "
                "Validation: loss=%.6f, policy=%.6f, value=%.6f, top-1=%.2f%%, top-3=%.2f%%",
                epoch + 1,
                training_metrics.loss,
                training_metrics.policy_loss,
                training_metrics.value_loss,
                training_metrics.top1_accuracy,
                training_metrics.top3_accuracy,
                validation_metrics.loss,
                validation_metrics.policy_loss,
                validation_metrics.value_loss,
                validation_metrics.top1_accuracy,
                validation_metrics.top3_accuracy,
            )

            if validation_metrics.policy_loss < state.best_validation_policy_loss:
                state.best_validation_policy_loss = validation_metrics.policy_loss

                LCheckpoint.save(
                    BEST_CHECKPOINT_NAME,
                    self.model,
                    self.optimizer,
                    state,
                    self.scaler,
                )

                logger.info(
                    "New best checkpoint saved | validation loss: %.6f",
                    state.best_validation_policy_loss,
                )

            LCheckpoint.save(
                LATEST_CHECKPOINT_NAME,
                self.model,
                self.optimizer,
                state,
                self.scaler,
            )

        return state

    def _train_epoch(self) -> LEpochMetrics:
        """
        Train the model for one epoch and calculate its average losses
        and top-1 and top-3 accuracies.

        Returns:
            A tuple containing the average total, policy, and value losses,
            followed by top-1 and top-3 accuracies as percentages.
        """

        self.model.train()

        accumulator = LEpochAccumulator.create(self.device)
        total_batches = len(self.training_loader)

        logger.info("Training - %d batches", total_batches)

        for batch_index, batch in enumerate(self.training_loader, 1):
            batch = self._move_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)
            loss, policy_loss, value_loss, policy_outputs = self._calculate_losses(batch)
            inputs, move_targets, _ = batch

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            accumulator.update(LEpochBatch(
                loss,
                policy_loss,
                value_loss,
                policy_outputs,
                move_targets,
                inputs.size(0),
            ))

            if batch_index % LOGGING_INTERVAL == 0:
                logger.info(
                    "Training batch %d/%d (%d examples)",
                    batch_index,
                    total_batches,
                    accumulator.total_examples,
                )

        return LEpochMetrics.from_accumulator(accumulator)

    def _validate_epoch(self) -> LEpochMetrics:
        """
        Evaluate the model on the validation set and calculate its average
        losses and top-1 and top-3 accuracies.

        Returns:
            A tuple containing the average total, policy, and value losses,
            followed by top-1 and top-3 accuracies as percentages.
        """

        self.model.eval()

        accumulator = LEpochAccumulator.create(self.device)
        total_batches = len(self.validation_loader)

        logger.info("Validation - %d batches", total_batches)

        with torch.inference_mode():
            for batch_index, batch in enumerate(self.validation_loader, 1):
                batch = self._move_batch(batch)
                loss, policy_loss, value_loss, policy_outputs = self._calculate_losses(batch)
                inputs, move_targets, _ = batch

                accumulator.update(LEpochBatch(
                    loss,
                    policy_loss,
                    value_loss,
                    policy_outputs,
                    move_targets,
                    inputs.size(0)
                ))

                if batch_index % LOGGING_INTERVAL == 0:
                    logger.info(
                        "Validation batch %d/%d (%d examples)",
                        batch_index,
                        total_batches,
                        accumulator.total_examples,
                    )

        return LEpochMetrics.from_accumulator(accumulator)
