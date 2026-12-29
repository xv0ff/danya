import os
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.amp import GradScaler

# Directory where checkpoints are stored.
CHECKPOINTS_PATH = Path("data/checkpoints")


class LCheckpoint:
    @staticmethod
    def save(
        name: str,
        model: nn.Module,
        optimizer: Optimizer,
        epoch: int,
        training_losses: list[float],
        validation_losses: list[float],
        best_validation_loss: float,
        scaler: GradScaler | None = None,
    ) -> None:
        """Save the current model and training state."""

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_losses": training_losses,
            "validation_losses": validation_losses,
            "best_validation_loss": best_validation_loss,
            "grad_scaler_state_dict": scaler.state_dict() if scaler is not None else None
        }

        checkpoint_path = CHECKPOINTS_PATH / f"{name}.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(checkpoint, checkpoint_path)

    @staticmethod
    def load(
        name: str,
        model: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        scaler: GradScaler | None = None,
    ) -> tuple[int, list[float], list[float], float]:
        """Restore the model, optimizer, and training history from a checkpoint."""

        checkpoint = torch.load(
            CHECKPOINTS_PATH / f"{name}.pt",
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        scaler_state = checkpoint.get("grad_scaler_state_dict")
        if scaler is not None and scaler_state is not None:
            scaler.load_state_dict(scaler_state)

        return (
            checkpoint["epoch"],
            checkpoint["training_losses"],
            checkpoint["validation_losses"],
            checkpoint["best_validation_loss"]
        )
