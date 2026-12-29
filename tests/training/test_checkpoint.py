from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from torch.optim import AdamW

from levi_roseman.training.checkpoint import LCheckpoint


class TestCheckpoint(TestCase):
    """Test saving and loading model checkpoints."""

    def setUp(self) -> None:
        """Initialize temporary checkpoint storage and test models."""

        self.temp_dir = TemporaryDirectory()
        self.checkpoints_path = Path(self.temp_dir.name)

        self.path_patcher = patch(
            "levi_roseman.training.checkpoint.CHECKPOINTS_PATH",
            self.checkpoints_path,
        )
        self.path_patcher.start()

        self.addCleanup(self.path_patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)

        self.model = nn.Linear(4, 2)
        self.optimizer = AdamW(self.model.parameters())

        self.name = "epoch-3"
        self.epoch = 3
        self.training_losses = [1.25, 0.85, 0.62]
        self.validation_losses = [1.30, 0.91, 0.70]
        self.best_validation_loss = 0.70

    def _initialize_optimizer(self) -> None:
        """Populate optimizer state with a single training step."""

        inputs = torch.randn(2, 4)
        targets = torch.randn(2, 2)

        loss = nn.MSELoss()(self.model(inputs), targets)
        loss.backward()
        self.optimizer.step()

    def test_save(self) -> None:
        """Save model and training state to the expected checkpoint path."""

        self._initialize_optimizer()

        LCheckpoint.save(
            self.name, self.model, self.optimizer,
            self.epoch, self.training_losses, self.validation_losses,
            self.best_validation_loss
        )

        checkpoint_path = self.checkpoints_path / f"{self.name}.pt"

        self.assertTrue(checkpoint_path.exists())

        checkpoint = torch.load(checkpoint_path, weights_only=True)

        self.assertEqual(checkpoint["epoch"], self.epoch)
        self.assertEqual(checkpoint["training_losses"], self.training_losses)
        self.assertEqual(checkpoint["validation_losses"], self.validation_losses)

    def test_load(self) -> None:
        """Restore model, optimizer, and loss histories from a checkpoint."""

        self._initialize_optimizer()

        LCheckpoint.save(
            self.name, self.model, self.optimizer,
            self.epoch, self.training_losses, self.validation_losses,
            self.best_validation_loss
        )

        restored_model = nn.Linear(4, 2)
        restored_optimizer = AdamW(restored_model.parameters())

        epoch, training_losses, validation_losses, best_validation_loss = LCheckpoint.load(
            self.name, restored_model,
            restored_optimizer, torch.device("cpu"),
        )

        # Verify that the epoch and loss histories were restored.
        self.assertEqual(epoch, self.epoch)
        self.assertEqual(training_losses, self.training_losses)
        self.assertEqual(validation_losses, self.validation_losses)
        self.assertEqual(best_validation_loss, self.best_validation_loss)

        # Verify that model parameters were restored.
        for original, restored in zip(self.model.parameters(), restored_model.parameters()):
            torch.testing.assert_close(original, restored)

        # Verify that optimizer state was restored.
        original_state = self.optimizer.state_dict()
        restored_state = restored_optimizer.state_dict()

        self.assertEqual(original_state["param_groups"], restored_state["param_groups"])

        for parameter_id, original_values in original_state["state"].items():
            restored_values = restored_state["state"][parameter_id]

            for key, value in original_values.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, restored_values[key])
                else:
                    self.assertEqual(value, restored_values[key])

    def test_load_missing_checkpoint(self) -> None:
        """Raise an error when the requested checkpoint does not exist."""

        with self.assertRaises(FileNotFoundError):
            LCheckpoint.load(self.name, self.model, self.optimizer, torch.device("cpu"))

    def test_save_and_restore_grad_scaler(self) -> None:
        """Save and restore the mixed-precision gradient scaler state."""

        scaler = torch.amp.GradScaler("cuda", enabled=False)

        LCheckpoint.save(
            self.name,
            self.model,
            self.optimizer,
            self.epoch,
            self.training_losses,
            self.validation_losses,
            self.best_validation_loss,
            scaler,
        )

        restored_model = nn.Linear(4, 2)
        restored_optimizer = AdamW(restored_model.parameters())
        restored_scaler = torch.amp.GradScaler("cuda", enabled=False)

        LCheckpoint.load(
            self.name,
            restored_model,
            restored_optimizer,
            torch.device("cpu"),
            restored_scaler,
        )

        self.assertEqual(
            restored_scaler.state_dict(),
            scaler.state_dict(),
        )
