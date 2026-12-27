import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from levi_roseman.training.checkpoint import LCheckpoint


class LTrainer:
    """Manage model training and validation."""

    def __init__(self, model: nn.Module, training_loader: DataLoader, validation_loader: DataLoader) -> None:
        """Initialize the trainer and its training components."""

        self.model = model
        self.training_loader = training_loader
        self.validation_loader = validation_loader

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = AdamW(self.model.parameters(), lr=0.001, weight_decay=0.01)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)

    def train(
        self,
        epochs: int,
        starting_epoch: int = 0,
        training_losses: list[float] | None = None,
        validation_losses: list[float] | None = None,
        best_validation_loss: float = float("inf")
    ) -> tuple[list[float], list[float]]:
        """
        Train the model for the specified number of epochs.

        Resumes from the provided starting epoch and loss histories when available.
        Saves the latest checkpoint after every epoch and updates the best checkpoint
        whenever the validation loss improves.

        Args:
            epochs: Number of additional epochs to train.
            starting_epoch: First epoch to execute, used when resuming training.
            training_losses: Previous training losses, if resuming.
            validation_losses: Previous validation losses, if resuming.
            best_validation_loss: Lowest validation loss recorded so far.

        Returns:
            A tuple containing the complete training and validation loss histories.
        """

        training_losses = training_losses if training_losses is not None else []
        validation_losses = validation_losses if validation_losses is not None else []

        for epoch in range(starting_epoch, starting_epoch + epochs):
            training_loss = self._train_epoch()
            validation_loss = self._validate_epoch()

            training_losses.append(training_loss)
            validation_losses.append(validation_loss)

            LCheckpoint.save(
                "latest", self.model, self.optimizer,
                epoch, training_losses, validation_losses,
                best_validation_loss
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss

                LCheckpoint.save(
                    "best", self.model, self.optimizer,
                    epoch, training_losses, validation_losses,
                    best_validation_loss
                )

        return training_losses, validation_losses

    def _train_epoch(self) -> float:
        """Train the model for one epoch and return the average loss."""

        self.model.train()

        total_loss = 0.0
        total_examples = 0

        for inputs, targets in self.training_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            total_examples += inputs.size(0)

        if total_examples == 0:
            raise ValueError("LDataLoader contains no examples.")

        return total_loss / total_examples

    def _validate_epoch(self) -> float:
        """Evaluate the model and return the average validation loss."""

        self.model.eval()

        total_loss = 0.0
        total_examples = 0

        with torch.inference_mode():
            for inputs, targets in self.validation_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item() * inputs.size(0)
                total_examples += inputs.size(0)

        if total_examples == 0:
            raise ValueError("LDataLoader contains no examples.")

        return total_loss / total_examples
