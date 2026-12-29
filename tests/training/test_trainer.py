from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from levi_roseman.training.trainer import LTrainer


class TestLTrainer(TestCase):
    """Tests for the LTrainer class."""

    def setUp(self) -> None:
        """Initialize a lightweight model and DataLoaders for testing."""

        # Create a small model that follows the expected input/output contract.
        self.model = nn.Sequential(nn.Flatten(), nn.Linear(67 * 8 * 8, 4672))

        # Generate synthetic chess positions and corresponding move IDs.
        inputs = torch.randn(16, 67, 8, 8)
        targets = torch.randint(0, 4672, (16,))

        # Create separate training and validation DataLoaders.
        self.training_loader = DataLoader(TensorDataset(inputs, targets), batch_size=4)
        self.validation_loader = DataLoader(TensorDataset(inputs, targets), batch_size=4)

        self.trainer = LTrainer(self.model, self.training_loader, self.validation_loader)

    def test_train_epoch(self) -> None:
        """Verify that training updates model parameters and returns a valid loss."""

        # Save the initial parameters to detect whether training updates them.
        initial_parameters = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        loss, top1, top3 = self.trainer._train_epoch()

        # At least one parameter should change after training.
        self.assertTrue(any(
            not torch.equal(initial, current)
            for initial, current in zip(initial_parameters, self.model.parameters())
        ))

        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
        self.assertGreaterEqual(loss, 0.0)
        self.assertGreaterEqual(top1, 0.0)
        self.assertLessEqual(top1, 100.0)
        self.assertGreaterEqual(top3, top1)
        self.assertLessEqual(top3, 100.0)

    def test_validate_epoch(self) -> None:
        """Verify that validation returns a valid loss without updating parameters."""

        # Save parameters before validation.
        initial_parameters = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        loss, top1, top3 = self.trainer._validate_epoch()

        # Ensure validation leaves all model parameters unchanged.
        for initial, current in zip(initial_parameters, self.model.parameters()):
            self.assertTrue(torch.equal(initial, current))

        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
        self.assertGreaterEqual(loss, 0.0)
        self.assertGreaterEqual(top1, 0.0)
        self.assertLessEqual(top1, 100.0)
        self.assertGreaterEqual(top3, top1)
        self.assertLessEqual(top3, 100.0)

    @patch("levi_roseman.training.trainer.LCheckpoint.save")
    def test_train(self, mock_save) -> None:
        """Verify that training returns losses and saves checkpoints each epoch."""

        epochs = 3

        training_losses, validation_losses = self.trainer.train(epochs)

        # Ensure both loss histories contain the expected number of entries.
        self.assertEqual(len(training_losses), epochs)
        self.assertEqual(len(validation_losses), epochs)

        # Ensure all recorded losses are finite.
        for loss in training_losses + validation_losses:
            self.assertTrue(torch.isfinite(torch.tensor(loss)).item())

        # Each epoch saves a latest checkpoint.
        # A best checkpoint is saved whenever validation loss improves.
        self.assertGreaterEqual(mock_save.call_count, epochs)

    def test_empty_loaders(self) -> None:
        """Verify that empty DataLoaders raise an appropriate error."""

        # Replace both loaders with empty datasets.
        empty_dataset = TensorDataset(torch.empty(0, 67, 8, 8), torch.empty(0, dtype=torch.long))
        empty_loader = DataLoader(empty_dataset, batch_size=4)

        self.trainer.training_loader = empty_loader
        self.trainer.validation_loader = empty_loader

        # Both methods should reject empty datasets instead of dividing by zero.
        with self.assertRaises(ValueError):
            self.trainer._train_epoch()

        with self.assertRaises(ValueError):
            self.trainer._validate_epoch()
