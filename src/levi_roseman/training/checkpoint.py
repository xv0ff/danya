from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer

CHECKPOINTS_PATH = Path("data/checkpoints")


class Checkpoint:
    @staticmethod
    def save(
        model: nn.Module,
        optimizer: Optimizer,
        epoch: int,
        training_losses: list[float],
        validation_losses: list[float]
    ) -> None:
        """Save the current model and training state."""

        if epoch <= 0:
            raise ValueError("epoch must be greater than zero.")

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_losses": training_losses,
            "validation_losses": validation_losses
        }

        checkpoint_path = CHECKPOINTS_PATH / f"epoch-{epoch}.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(checkpoint, checkpoint_path)

    @staticmethod
    def load(
        epoch: int,
        model: nn.Module,
        optimizer: Optimizer,
        device: torch.device
    ) -> tuple[list[float], list[float]]:
        """Restore the model, optimizer, and training history from a checkpoint."""

        if epoch <= 0:
            raise ValueError("epoch must be greater than zero.")

        checkpoint = torch.load(
            CHECKPOINTS_PATH / f"epoch-{epoch}.pt",
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        return checkpoint["training_losses"], checkpoint["validation_losses"]
