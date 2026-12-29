import logging

import torch
from torch import nn
from torch.optim import AdamW
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from levi_roseman.training.checkpoint import LCheckpoint

logger = logging.getLogger(__name__)


class LTrainer:
    """Train and evaluate a model using training and validation data."""

    def __init__(self, model: nn.Module, training_loader: DataLoader, validation_loader: DataLoader) -> None:
        """Initialize the trainer with a model, data loaders, and optimization components."""

        self.model = model
        self.training_loader = training_loader
        self.validation_loader = validation_loader

        self.criterion = nn.CrossEntropyLoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.optimizer = AdamW(self.model.parameters(), lr=0.0005, weight_decay=0.01)
        self.scaler = GradScaler("cuda", enabled=self.device.type == "cuda")

        self.model.to(self.device)

    def train(
        self,
        epochs: int,
        last_epoch: int = -1,
        training_losses: list[float] | None = None,
        validation_losses: list[float] | None = None,
        best_validation_loss: float = float("inf")
    ) -> tuple[list[float], list[float]]:
        """
        Train and validate the model for the specified number of epochs.

        Args:
            epochs: Number of additional epochs to train.
            last_epoch: Index of the last completed epoch, or -1 if starting from scratch.
            training_losses: Previously recorded training losses.
            validation_losses: Previously recorded validation losses.
            best_validation_loss: Lowest validation loss recorded so far.

        Returns:
            A tuple containing the updated training and validation loss
            histories.
        """

        training_losses = training_losses if training_losses is not None else []
        validation_losses = validation_losses if validation_losses is not None else []

        for epoch in range(last_epoch + 1, last_epoch + epochs + 1):
            logger.info("Epoch %d/%d", epoch + 1, last_epoch + epochs + 1)

            training_loss, training_top1, training_top3 = self._train_epoch()
            validation_loss, validation_top1, validation_top3 = self._validate_epoch()

            training_losses.append(training_loss)
            validation_losses.append(validation_loss)

            logger.info(
                "Epoch %d complete - training loss: %.6f, top-1: %.2f%%, "
                "top-3: %.2f%% - validation loss: %.6f, top-1: %.2f%%, "
                "top-3: %.2f%%",
                epoch + 1,
                training_loss,
                training_top1,
                training_top3,
                validation_loss,
                validation_top1,
                validation_top3,
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss

                LCheckpoint.save(
                    "best", self.model, self.optimizer,
                    epoch, training_losses, validation_losses,
                    best_validation_loss, self.scaler
                )

            LCheckpoint.save(
                "latest", self.model, self.optimizer,
                epoch, training_losses, validation_losses,
                best_validation_loss, self.scaler
            )

        return training_losses, validation_losses

    def _train_epoch(self) -> tuple[float, float, float]:
        """
        Train the model for one epoch and calculate its average loss and
        top-1 and top-3 accuracies.

        Returns:
            A tuple containing the average training loss, top-1 accuracy,
            and top-3 accuracy, with accuracies expressed as percentages.
        """

        self.model.train()

        total_examples = 0
        total_loss = torch.zeros(1, device=self.device)
        top1_correct = torch.zeros(1, device=self.device, dtype=torch.long)
        top3_correct = torch.zeros(1, device=self.device, dtype=torch.long)
        total_batches = len(self.training_loader)

        logger.info("Training - %d batches", total_batches)

        for batch_index, (inputs, targets) in enumerate(self.training_loader, start=1):
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", torch.float16, self.device.type == "cuda"):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.detach() * inputs.size(0)
            total_examples += inputs.size(0)
            top1_correct += outputs.topk(1, dim=1).indices.eq(targets.view(-1, 1)).sum()
            top3_correct += outputs.topk(3, dim=1).indices.eq(targets.view(-1, 1)).sum()

            logger.info(
                "Training batch %d/%d (%d examples)",
                batch_index,
                total_batches,
                total_examples,
            )

        if total_examples == 0:
            raise ValueError("LDataLoader contains no examples.")

        loss_value = (total_loss / total_examples).item()
        top1_accuracy = 100 * top1_correct.item() / total_examples
        top3_accuracy = 100 * top3_correct.item() / total_examples

        return loss_value, top1_accuracy, top3_accuracy

    def _validate_epoch(self) -> tuple[float, float, float]:
        """
        Evaluate the model on the validation set and calculate its average
        loss and top-1 and top-3 accuracies.

        Returns:
            A tuple containing the average validation loss, top-1 accuracy,
            and top-3 accuracy, with accuracies expressed as percentages.
        """

        self.model.eval()

        total_examples = 0
        total_loss = torch.zeros(1, device=self.device)
        top1_correct = torch.zeros(1, device=self.device, dtype=torch.long)
        top3_correct = torch.zeros(1, device=self.device, dtype=torch.long)
        total_batches = len(self.validation_loader)

        logger.info("Validation - %d batches", total_batches)

        with torch.inference_mode():
            for batch_index, (inputs, targets) in enumerate(self.validation_loader, start=1):
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", torch.float16, self.device.type == "cuda"):
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)

                total_loss += loss.detach() * inputs.size(0)
                total_examples += inputs.size(0)
                top1_correct += outputs.topk(1, dim=1).indices.eq(targets.view(-1, 1)).sum()
                top3_correct += outputs.topk(3, dim=1).indices.eq(targets.view(-1, 1)).sum()

                logger.info(
                    "Validation batch %d/%d (%d examples)",
                    batch_index,
                    total_batches,
                    total_examples,
                )

        if total_examples == 0:
            raise ValueError("LDataLoader contains no examples.")

        loss_value = (total_loss / total_examples).item()
        top1_accuracy = 100 * top1_correct.item() / total_examples
        top3_accuracy = 100 * top3_correct.item() / total_examples

        return loss_value, top1_accuracy, top3_accuracy
