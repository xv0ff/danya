import logging
from dataclasses import dataclass

import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from danya.config import (
    CHECKPOINT_BEST_NAME,
    CHECKPOINT_LATEST_NAME,
    LOSS_AUXILIARY_WEIGHT,
    LOSS_VALUE_WEIGHT,
    METRICS_ACCURACY_PERCENT_SCALE,
    OPTIMIZER_LEARNING_RATE,
    OPTIMIZER_WEIGHT_DECAY,
    SCHEDULER_FACTOR,
    SCHEDULER_MIN_LEARNING_RATE,
    SCHEDULER_MODE,
    SCHEDULER_PATIENCE,
    SCHEDULER_THRESHOLD,
    TRAINING_LOGGING_INTERVAL_BATCHES,
)
from danya.training.engine.checkpoint import LCheckpoint, LTrainingState

# Batched board tensors paired with their training targets.
LTrainingBatch = tuple[torch.Tensor, dict[str, torch.Tensor]]

# Total loss, per-head losses, and model predictions for one batch.
LBatchLossResult = tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]

# Maps each training target to its required PyTorch dtype.
TARGET_DTYPES = {
    "policy": torch.long,
    "value": torch.float32,
    "moved_piece": torch.long,
    "captured_piece": torch.long,
    "gives_check": torch.float32,
    "from_square": torch.long,
    "to_square": torch.long,
    "legal_moves": torch.float32,
    "attacked_squares": torch.float32,
    "defended_squares": torch.float32,
    "is_pinned": torch.float32,
    "is_passed_pawn": torch.float32,
    "material_balance": torch.float32,
}


@dataclass(frozen=True)
class LEpochBatch:
    """Store model outputs, targets, and losses for a single batch."""

    loss: torch.Tensor
    losses: dict[str, torch.Tensor]
    outputs: dict[str, torch.Tensor]
    targets: dict[str, torch.Tensor]
    batch_size: int


@dataclass
class LEpochAccumulator:
    """Accumulate weighted losses and policy accuracies for an epoch."""

    total_examples: int
    total_loss: torch.Tensor
    total_losses: dict[str, torch.Tensor]
    top1_correct: torch.Tensor
    top3_correct: torch.Tensor

    @classmethod
    def create(cls, device: torch.device) -> LEpochAccumulator:
        """Create an empty accumulator on the specified device.

        Args:
            device: Device on which to store accumulated tensors.

        Returns:
            An empty epoch accumulator.
        """

        return cls(
            0,
            torch.zeros(1, device=device),
            {},
            torch.zeros(1, device=device, dtype=torch.long),
            torch.zeros(1, device=device, dtype=torch.long)
        )

    def update(self, epoch_batch: LEpochBatch) -> None:
        """Update epoch totals and top-k accuracy counters.

        Args:
            epoch_batch: Batch results to add to the epoch totals.
        """

        self.total_loss += epoch_batch.loss.detach() * epoch_batch.batch_size
        self.total_examples += epoch_batch.batch_size

        for name, loss in epoch_batch.losses.items():
            if name not in self.total_losses:
                self.total_losses[name] = torch.zeros_like(loss.detach())

            self.total_losses[name] += loss.detach() * epoch_batch.batch_size

        policy_outputs = epoch_batch.outputs["policy"]
        policy_targets = epoch_batch.targets["policy"]

        top3_predictions = policy_outputs.topk(3, dim=1).indices
        matches = top3_predictions.eq(policy_targets.unsqueeze(1))

        self.top1_correct += matches[:, :1].sum()
        self.top3_correct += matches.sum()


@dataclass(frozen=True)
class LEpochMetrics:
    """Store loss and accuracy metrics for a training or validation epoch."""

    loss: float
    losses: dict[str, float]
    top1_accuracy: float
    top3_accuracy: float

    @classmethod
    def from_accumulator(cls, accumulator: LEpochAccumulator) -> LEpochMetrics:
        """Calculate epoch metrics from accumulated batch statistics.

        Args:
            accumulator: Accumulated losses and accuracy counts for the epoch.

        Returns:
            Mean losses and top-1 and top-3 policy accuracies.
        """

        if accumulator.total_examples == 0:
            raise ValueError("Cannot calculate metrics for an empty epoch.")

        return cls(
            (accumulator.total_loss / accumulator.total_examples).item(),
            {
                name: (loss / accumulator.total_examples).item()
                for name, loss in accumulator.total_losses.items()
            },
            METRICS_ACCURACY_PERCENT_SCALE * accumulator.top1_correct.item() / accumulator.total_examples,
            METRICS_ACCURACY_PERCENT_SCALE * accumulator.top3_correct.item() / accumulator.total_examples
        )


logger = logging.getLogger(__name__)


class LTrainer:
    """Train and evaluate a model using training and validation data."""

    def __init__(self, model: nn.Module, training_loader: DataLoader, validation_loader: DataLoader) -> None:
        """Initialize the trainer and its optimization components."""

        self.model = model
        self.training_loader = training_loader
        self.validation_loader = validation_loader

        self.policy_criterion = nn.CrossEntropyLoss()
        self.value_criterion = nn.MSELoss()
        self.classification_criterion = nn.CrossEntropyLoss()
        self.binary_criterion = nn.BCEWithLogitsLoss()
        self.regression_criterion = nn.SmoothL1Loss()

        # Maps each prediction head to its target and loss criterion.
        self.loss_config = {
            "policy": self.policy_criterion,
            "value": self.value_criterion,
            "moved_piece": self.classification_criterion,
            "captured_piece": self.classification_criterion,
            "gives_check": self.binary_criterion,
            "from_square": self.classification_criterion,
            "to_square": self.classification_criterion,
            "legal_moves": self.binary_criterion,
            "attacked_squares": self.binary_criterion,
            "defended_squares": self.binary_criterion,
            "is_pinned": self.binary_criterion,
            "is_passed_pawn": self.binary_criterion,
            "material_balance": self.regression_criterion
        }

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.scaler = GradScaler("cuda", enabled=True)
        else:
            self.device = torch.device("cpu")
            self.scaler = GradScaler("cuda", enabled=False)

        self.model.to(self.device)
        if self.device.type == "cuda":
            self.model = torch.compile(self.model)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=OPTIMIZER_LEARNING_RATE,
            weight_decay=OPTIMIZER_WEIGHT_DECAY
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode=SCHEDULER_MODE,
            factor=SCHEDULER_FACTOR,
            patience=SCHEDULER_PATIENCE,
            threshold=SCHEDULER_THRESHOLD,
            min_lr=SCHEDULER_MIN_LEARNING_RATE
        )

    @staticmethod
    def _format_losses(losses: dict[str, float]) -> str:
        """Format named loss values as comma-separated, six-decimal pairs.

        Args:
            losses: Loss values keyed by prediction head.

        Returns:
            Formatted name-value pairs.
        """

        return ", ".join(f"{name}={loss:.6f}" for name, loss in losses.items())

    def _move_batch(self, batch: LTrainingBatch) -> LTrainingBatch:
        """Move a batch to the trainer device and convert target dtypes.

        Args:
            batch: Board inputs and target tensors.

        Returns:
            Inputs and targets on the trainer device with expected dtypes.
        """

        inputs, targets = batch
        inputs = inputs.to(self.device, torch.float32, True)

        targets = {
            name: tensor.to(self.device, TARGET_DTYPES[name], True)
            for name, tensor in targets.items()
        }

        return inputs, targets

    def _calculate_losses(self, batch: LTrainingBatch) -> LBatchLossResult:
        """Run the model and calculate losses for every prediction head.

        Args:
            batch: Board inputs and target tensors on the trainer device.

        Returns:
            Combined loss, individual head losses, and model outputs.
        """

        inputs, targets = batch

        with torch.amp.autocast("cuda", torch.float16, enabled=self.device.type == "cuda"):
            policy, value, auxiliary = self.model(inputs)
            outputs = {"policy": policy, "value": value, **auxiliary}

            losses = {
                name: criterion(outputs[name], targets[name])
                for name, criterion in self.loss_config.items()
            }

            auxiliary_loss = sum(
                losses[name]
                for name in self.loss_config
                if name not in ("policy", "value")
            )

            loss = (
                losses["policy"]
                + LOSS_VALUE_WEIGHT * losses["value"]
                + LOSS_AUXILIARY_WEIGHT * auxiliary_loss
            )

        return loss, losses, outputs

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
            logger.info("Epoch %d/%d", epoch, final_epoch + 1)

            training_metrics = self._train_epoch()
            validation_metrics = self._validate_epoch()

            self.scheduler.step(validation_metrics.losses["policy"])
            state.training_losses.append(training_metrics.loss)
            state.validation_losses.append(validation_metrics.loss)
            state.last_epoch = epoch

            logger.info(
                "Epoch %d complete | "
                "Training: loss=%.6f, losses=[%s], top-1=%.2f%%, top-3=%.2f%% | "
                "Validation: loss=%.6f, losses=[%s], top-1=%.2f%%, top-3=%.2f%%",
                epoch + 1,
                training_metrics.loss,
                self._format_losses(training_metrics.losses),
                training_metrics.top1_accuracy,
                training_metrics.top3_accuracy,
                validation_metrics.loss,
                self._format_losses(validation_metrics.losses),
                validation_metrics.top1_accuracy,
                validation_metrics.top3_accuracy
            )

            if validation_metrics.losses["policy"] < state.best_validation_policy_loss:
                state.best_validation_policy_loss = validation_metrics.losses["policy"]

                LCheckpoint.save(
                    CHECKPOINT_BEST_NAME,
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
                CHECKPOINT_LATEST_NAME,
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
            Average epoch losses and policy top-1 and top-3 accuracies.
        """

        self.model.train()

        accumulator = LEpochAccumulator.create(self.device)
        total_batches = len(self.training_loader)

        logger.info("Training - %d batches", total_batches)

        for batch_index, batch in enumerate(self.training_loader, 1):
            batch = self._move_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)
            loss, losses, outputs = self._calculate_losses(batch)
            _, targets = batch

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            accumulator.update(LEpochBatch(
                loss,
                losses,
                outputs,
                targets,
                targets["policy"].size(0),
            ))

            if batch_index % TRAINING_LOGGING_INTERVAL_BATCHES == 0:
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
            Average epoch losses and policy top-1 and top-3 accuracies.
        """

        self.model.eval()

        accumulator = LEpochAccumulator.create(self.device)
        total_batches = len(self.validation_loader)

        logger.info("Validation - %d batches", total_batches)

        with torch.inference_mode():
            for batch_index, batch in enumerate(self.validation_loader, 1):
                batch = self._move_batch(batch)
                loss, losses, outputs = self._calculate_losses(batch)
                _, targets = batch

                accumulator.update(LEpochBatch(
                    loss,
                    losses,
                    outputs,
                    targets,
                    targets["policy"].size(0),
                ))

                if batch_index % TRAINING_LOGGING_INTERVAL_BATCHES == 0:
                    logger.info(
                        "Validation batch %d/%d (%d examples)",
                        batch_index,
                        total_batches,
                        accumulator.total_examples,
                    )

        return LEpochMetrics.from_accumulator(accumulator)
