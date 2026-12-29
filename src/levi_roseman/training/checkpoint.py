from pathlib import Path
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer

# Directory where checkpoints are stored.
CHECKPOINTS_PATH = Path("data/checkpoints")


@dataclass
class LTrainingState:
    """Store training progress across epochs."""

    last_epoch: int = -1
    training_losses: list[float] = field(default_factory=list)
    validation_losses: list[float] = field(default_factory=list)
    best_validation_policy_loss: float = float("inf")


class LCheckpoint:
    @staticmethod
    def save(
        name: str,
        model: nn.Module,
        optimizer: Optimizer,
        state: LTrainingState,
        scaler: GradScaler | None = None,
    ) -> None:
        """Save the model, optimizer, and training state."""

        checkpoint = {
            "epoch": state.last_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_losses": state.training_losses,
            "validation_losses": state.validation_losses,
            "best_validation_policy_loss": state.best_validation_policy_loss,
            "grad_scaler_state_dict": scaler.state_dict() if scaler is not None else None,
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
    ) -> LTrainingState:
        """Restore the model, optimizer, and training state from a checkpoint."""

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

        best_validation_policy_loss = checkpoint.get(
            "best_validation_policy_loss",
            checkpoint.get("best_validation_loss", float("inf")),
        )

        return LTrainingState(
            last_epoch=checkpoint["epoch"],
            training_losses=checkpoint["training_losses"],
            validation_losses=checkpoint["validation_losses"],
            best_validation_policy_loss=best_validation_policy_loss,
        )
