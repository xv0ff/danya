from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

from danya.training.engine.checkpoint import LTrainingState
from danya.training.engine.trainer import LTrainer


class PolicyValueAuxiliaryModel(nn.Module):
    """Small model matching the policy, value, and auxiliary head contract."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(67 * 8 * 8, 32), nn.ReLU())
        self.policy_head = nn.Linear(32, 4672)
        self.value_head = nn.Linear(32, 1)
        self.auxiliary_heads = nn.ModuleDict({
            "moved_piece": nn.Linear(32, 6),
            "captured_piece": nn.Linear(32, 13),
            "gives_check": nn.Linear(32, 1),
            "from_square": nn.Linear(32, 64),
            "to_square": nn.Linear(32, 64),
            "legal_moves": nn.Linear(32, 4672),
            "attacked_squares": nn.Linear(32, 2 * 8 * 8),
            "defended_squares": nn.Linear(32, 2 * 8 * 8),
            "is_pinned": nn.Linear(32, 2 * 8 * 8),
            "is_passed_pawn": nn.Linear(32, 2 * 8 * 8),
            "material_balance": nn.Linear(32, 1),
        })

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        features = self.shared(inputs)
        auxiliary = {
            name: head(features)
            for name, head in self.auxiliary_heads.items()
        }

        for name in ("attacked_squares", "defended_squares", "is_pinned", "is_passed_pawn"):
            auxiliary[name] = auxiliary[name].reshape(-1, 2, 8, 8)

        auxiliary["gives_check"] = auxiliary["gives_check"].squeeze(-1)
        auxiliary["material_balance"] = auxiliary["material_balance"].squeeze(-1)

        return self.policy_head(features), self.value_head(features).squeeze(-1), auxiliary


class TestLTrainer(TestCase):
    """Tests for the LTrainer class."""

    def setUp(self) -> None:
        """Initialize a lightweight model and dictionary-target DataLoaders."""

        self.model = PolicyValueAuxiliaryModel()
        inputs = torch.randn(16, 67, 8, 8)
        targets = {
            "policy": torch.randint(0, 4672, (16,), dtype=torch.uint16),
            "value": torch.randint(-1, 2, (16,), dtype=torch.int8),
            "moved_piece": torch.randint(0, 6, (16,), dtype=torch.uint8),
            "captured_piece": torch.randint(0, 7, (16,), dtype=torch.uint8),
            "gives_check": torch.randint(0, 2, (16,), dtype=torch.bool),
            "from_square": torch.randint(0, 64, (16,), dtype=torch.uint8),
            "to_square": torch.randint(0, 64, (16,), dtype=torch.uint8),
            "legal_moves": torch.randint(0, 2, (16, 4672), dtype=torch.uint8),
            "attacked_squares": torch.randint(0, 2, (16, 2, 8, 8), dtype=torch.uint8),
            "defended_squares": torch.randint(0, 2, (16, 2, 8, 8), dtype=torch.uint8),
            "is_pinned": torch.randint(0, 2, (16, 2, 8, 8), dtype=torch.uint8),
            "is_passed_pawn": torch.randint(0, 2, (16, 2, 8, 8), dtype=torch.uint8),
            "material_balance": torch.randint(-39, 40, (16,), dtype=torch.int16),
        }
        examples = [
            (inputs[index], {name: target[index] for name, target in targets.items()})
            for index in range(len(inputs))
        ]

        self.training_loader = DataLoader(examples, batch_size=4)
        self.validation_loader = DataLoader(examples, batch_size=4)
        self.trainer = LTrainer(self.model, self.training_loader, self.validation_loader)

    def test_move_batch_converts_target_dtypes_without_changing_piece_indices(self) -> None:
        batch = next(iter(self.training_loader))
        _, targets = self.trainer._move_batch(batch)

        torch.testing.assert_close(targets["value"], batch[1]["value"].float())
        torch.testing.assert_close(
            targets["moved_piece"],
            batch[1]["moved_piece"].long(),
        )

    def test_train_epoch(self) -> None:
        """Verify that training updates model parameters and returns valid losses."""

        initial_parameters = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        metrics = self.trainer._train_epoch()

        self.assertTrue(any(
            not torch.equal(initial, current)
            for initial, current in zip(initial_parameters, self.model.parameters())
        ))
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)).item())
        self.assertIn("moved_piece", metrics.losses)
        self.assertIn("policy", metrics.losses)
        self.assertGreaterEqual(metrics.top1_accuracy, 0.0)
        self.assertLessEqual(metrics.top1_accuracy, 100.0)
        self.assertGreaterEqual(metrics.top3_accuracy, metrics.top1_accuracy)
        self.assertLessEqual(metrics.top3_accuracy, 100.0)

    def test_validate_epoch(self) -> None:
        """Verify validation leaves model parameters unchanged."""

        initial_parameters = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        metrics = self.trainer._validate_epoch()

        for initial, current in zip(initial_parameters, self.model.parameters()):
            self.assertTrue(torch.equal(initial, current))

        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)).item())
        self.assertIn("moved_piece", metrics.losses)
        self.assertIn("policy", metrics.losses)
        self.assertGreaterEqual(metrics.top1_accuracy, 0.0)
        self.assertLessEqual(metrics.top1_accuracy, 100.0)
        self.assertGreaterEqual(metrics.top3_accuracy, metrics.top1_accuracy)
        self.assertLessEqual(metrics.top3_accuracy, 100.0)

    @patch("danya.training.engine.trainer.LCheckpoint.save")
    def test_train(self, mock_save) -> None:
        """Verify training returns losses and saves checkpoints each epoch."""

        epochs = 3
        state = self.trainer.train(epochs)

        self.assertIsInstance(state, LTrainingState)
        self.assertEqual(state.last_epoch, epochs - 1)
        self.assertEqual(len(state.training_losses), epochs)
        self.assertEqual(len(state.validation_losses), epochs)
        self.assertTrue(all(torch.isfinite(torch.tensor(loss)) for loss in (
            state.training_losses + state.validation_losses
        )))
        self.assertGreaterEqual(mock_save.call_count, epochs)

    def test_empty_loaders(self) -> None:
        """Verify empty DataLoaders raise instead of dividing by zero."""

        empty_loader = DataLoader([], batch_size=4)

        self.trainer.training_loader = empty_loader
        self.trainer.validation_loader = empty_loader

        with self.assertRaises(ValueError):
            self.trainer._train_epoch()

        with self.assertRaises(ValueError):
            self.trainer._validate_epoch()
