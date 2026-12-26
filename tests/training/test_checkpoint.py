from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from torch.optim import AdamW

from levi_roseman.training.checkpoint import Checkpoint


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

        self.training_losses = [1.25, 0.85, 0.62]
        self.validation_losses = [1.30, 0.91, 0.70]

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

        Checkpoint.save(
            self.model,
            self.optimizer,
            3,
            self.training_losses,
            self.validation_losses,
        )

        checkpoint_path = self.checkpoints_path / "epoch-3.pt"

        self.assertTrue(checkpoint_path.exists())

    def test_load(self) -> None:
        """Restore model, optimizer, and loss histories from a checkpoint."""

        self._initialize_optimizer()

        # Save the original model and optimizer state.
        Checkpoint.save(
            self.model,
            self.optimizer,
            3,
            self.training_losses,
            self.validation_losses,
        )

        # Create fresh objects to receive the saved state.
        restored_model = nn.Linear(4, 2)
        restored_optimizer = AdamW(restored_model.parameters())

        training_losses, validation_losses = Checkpoint.load(
            3,
            restored_model,
            restored_optimizer,
            torch.device("cpu"),
        )

        # Verify that model parameters were restored.
        for original, restored in zip(
            self.model.parameters(),
            restored_model.parameters(),
        ):
            torch.testing.assert_close(original, restored)

        # Verify that optimizer state was restored.
        original_state = self.optimizer.state_dict()
        restored_state = restored_optimizer.state_dict()

        self.assertEqual(
            original_state["param_groups"],
            restored_state["param_groups"],
        )

        for parameter_id, original_values in original_state["state"].items():
            restored_values = restored_state["state"][parameter_id]

            for key, value in original_values.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, restored_values[key])
                else:
                    self.assertEqual(value, restored_values[key])

        self.assertEqual(training_losses, self.training_losses)
        self.assertEqual(validation_losses, self.validation_losses)

    def test_save_rejects_invalid_epoch(self) -> None:
        """Reject checkpoint saves with nonpositive epoch numbers."""

        with self.assertRaises(ValueError):
            Checkpoint.save(
                self.model,
                self.optimizer,
                0,
                self.training_losses,
                self.validation_losses,
            )

    def test_load_rejects_invalid_epoch(self) -> None:
        """Reject checkpoint loads with nonpositive epoch numbers."""

        with self.assertRaises(ValueError):
            Checkpoint.load(
                0,
                self.model,
                self.optimizer,
                torch.device("cpu"),
            )
