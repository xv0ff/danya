from unittest import TestCase
from unittest.mock import call, patch

import torch
from torch.utils.data import RandomSampler, SequentialSampler, TensorDataset

from levi_roseman.training.loader import LDataLoader


class TestLDataLoader(TestCase):
    def setUp(self) -> None:
        self.dataset = self._create_test_dataset()

    @staticmethod
    def _create_test_dataset() -> TensorDataset:
        """Create a small dataset for testing DataLoader behavior."""

        boards = torch.randn(10, 18, 8, 8)
        moves = torch.randint(0, 100, (10,))
        halfmove_clocks = torch.rand(10)

        return TensorDataset(boards, moves, halfmove_clocks)

    def test_init(self):
        """Initialize a DataLoader with the specified configuration."""

        loader = LDataLoader(self.dataset, batch_size=4, shuffle=True)

        self.assertIs(loader.dataset, self.dataset)
        self.assertEqual(loader.batch_size, 4)
        self.assertIsInstance(loader.sampler, RandomSampler)

    def test_init_defaults(self):
        """Initialize a DataLoader using its default configuration."""

        loader = LDataLoader(self.dataset)

        self.assertIs(loader.dataset, self.dataset)
        self.assertEqual(loader.batch_size, 64)
        self.assertIsInstance(loader.sampler, SequentialSampler)

    def test_create(self):
        """Create training and validation DataLoaders."""

        training_dataset = self._create_test_dataset()
        validation_dataset = self._create_test_dataset()

        with patch(
            "levi_roseman.training.loader.LDataset",
            side_effect=[training_dataset, validation_dataset],
        ) as mock_dataset:
            training_loader, validation_loader = LDataLoader.create(batch_size=4)

        self.assertIs(training_loader.dataset, training_dataset)
        self.assertIs(validation_loader.dataset, validation_dataset)

        self.assertEqual(training_loader.batch_size, 4)
        self.assertEqual(validation_loader.batch_size, 4)

        self.assertIsInstance(training_loader.sampler, RandomSampler)
        self.assertIsInstance(validation_loader.sampler, SequentialSampler)

        mock_dataset.assert_has_calls([
            call("training"),
            call("validation"),
        ])

        self.assertEqual(mock_dataset.call_count, 2)

    def test_create_default_batch_size(self):
        """Create training and validation DataLoaders with the default batch size."""

        training_dataset = self._create_test_dataset()
        validation_dataset = self._create_test_dataset()

        with patch(
            "levi_roseman.training.loader.LDataset",
            side_effect=[training_dataset, validation_dataset],
        ):
            training_loader, validation_loader = LDataLoader.create()

        self.assertEqual(training_loader.batch_size, 64)
        self.assertEqual(validation_loader.batch_size, 64)

    def test_batch_shapes(self):
        """Verify that batches contain tensors with the expected shapes."""

        loader = LDataLoader(self.dataset, batch_size=4)
        boards, moves, halfmove_clocks = next(iter(loader))

        self.assertEqual(boards.shape, (4, 18, 8, 8))
        self.assertEqual(moves.shape, (4,))
        self.assertEqual(halfmove_clocks.shape, (4,))

    def test_batch_contents(self):
        """Verify that batching preserves the original dataset values."""

        loader = LDataLoader(self.dataset, batch_size=10, shuffle=False)
        boards, moves, halfmove_clocks = next(iter(loader))
        expected_boards, expected_moves, expected_clocks = self.dataset[:]

        self.assertTrue(torch.equal(boards, expected_boards))
        self.assertTrue(torch.equal(moves, expected_moves))
        self.assertTrue(torch.equal(halfmove_clocks, expected_clocks))

    def test_last_batch_size(self):
        """Verify that the final batch contains remaining examples."""

        loader = LDataLoader(self.dataset, batch_size=4, shuffle=False)
        batches = list(loader)

        self.assertEqual(len(batches), 3)
        self.assertEqual(batches[0][0].shape[0], 4)
        self.assertEqual(batches[1][0].shape[0], 4)
        self.assertEqual(batches[2][0].shape[0], 2)
