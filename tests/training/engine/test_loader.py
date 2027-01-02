from unittest import TestCase
from unittest.mock import call, patch

import torch
from torch.utils.data import Sampler, TensorDataset

from danya.training.engine.batch_sampler import LBatchSampler
from danya.training.engine.loader import DATALOADER_BATCH_SIZE, LDataLoader


class TestLDataLoader(TestCase):
    """Tests for the LDataLoader class."""

    def setUp(self) -> None:
        self.dataset = self._create_test_dataset()

    @staticmethod
    def _create_test_dataset() -> TensorDataset:
        """Create a small dataset for testing DataLoader behavior."""

        boards = torch.randn(10, 67, 8, 8)
        moves = torch.randint(0, 100, (10,))
        outcomes = torch.randn(10)

        dataset = TensorDataset(boards, moves, outcomes)
        dataset._chunk_sizes = [10]
        return dataset

    def test_init(self) -> None:
        """Initialize a DataLoader with the specified configuration."""

        loader = LDataLoader(
            self.dataset,
            batch_sampler=LBatchSampler(self.dataset, 4, True),
            pin_memory=True,
            num_workers=0
        )

        self.assertIs(loader.dataset, self.dataset)
        self.assertIsInstance(loader.batch_sampler, LBatchSampler)
        self.assertIsNone(loader.batch_size)
        self.assertTrue(loader.pin_memory)
        self.assertEqual(loader.num_workers, 0)
        self.assertFalse(loader.persistent_workers)

    def test_init_defaults(self) -> None:
        """Initialize a DataLoader using its default configuration."""

        loader = LDataLoader(self.dataset)

        self.assertIs(loader.dataset, self.dataset)
        self.assertIsInstance(loader.batch_sampler, Sampler)
        self.assertEqual(loader.batch_size, 1)
        self.assertFalse(loader.pin_memory)
        self.assertEqual(loader.num_workers, 0)
        self.assertFalse(loader.persistent_workers)

    def test_create(self) -> None:
        """Create training and validation DataLoaders."""

        training_dataset = self._create_test_dataset()
        validation_dataset = self._create_test_dataset()

        with patch(
            "danya.training.engine.loader.LDataset",
            side_effect=[training_dataset, validation_dataset],
        ) as mock_dataset:
            training_loader, validation_loader = LDataLoader.create(4, num_workers=0)

        self.assertIs(training_loader.dataset, training_dataset)
        self.assertIs(validation_loader.dataset, validation_dataset)

        self.assertIsInstance(training_loader.batch_sampler, LBatchSampler)
        self.assertIsInstance(validation_loader.batch_sampler, LBatchSampler)
        self.assertEqual(training_loader.batch_sampler._batch_size, 4)
        self.assertEqual(validation_loader.batch_sampler._batch_size, 4)
        self.assertEqual(training_loader.num_workers, 0)
        self.assertEqual(validation_loader.num_workers, 0)
        self.assertFalse(training_loader.persistent_workers)
        self.assertFalse(validation_loader.persistent_workers)

        mock_dataset.assert_has_calls([call("training"), call("validation")])

        self.assertEqual(mock_dataset.call_count, 2)

    @patch("danya.training.engine.loader.torch.cuda.is_available", return_value=True)
    def test_create_enables_pin_memory_on_cuda(self, mock_cuda_available) -> None:
        """Enable pinned memory for both loaders when CUDA is available."""

        training_dataset = self._create_test_dataset()
        validation_dataset = self._create_test_dataset()

        with patch(
            "danya.training.engine.loader.LDataset",
            side_effect=[training_dataset, validation_dataset],
        ):
            training_loader, validation_loader = LDataLoader.create(num_workers=0)

        mock_cuda_available.assert_called_once()
        self.assertTrue(training_loader.pin_memory)
        self.assertTrue(validation_loader.pin_memory)

    def test_create_default_batch_size(self) -> None:
        """Create training and validation DataLoaders with the default batch size."""

        training_dataset = self._create_test_dataset()
        validation_dataset = self._create_test_dataset()

        with patch(
            "danya.training.engine.loader.LDataset",
            side_effect=[training_dataset, validation_dataset],
        ):
            training_loader, validation_loader = LDataLoader.create(num_workers=0)

        self.assertEqual(training_loader.batch_sampler._batch_size, DATALOADER_BATCH_SIZE)
        self.assertEqual(validation_loader.batch_sampler._batch_size, DATALOADER_BATCH_SIZE)

    def test_batch_shapes(self) -> None:
        """Verify that batches contain tensors with the expected shapes."""

        loader = LDataLoader(self.dataset, 4, num_workers=0)
        boards, moves, outcomes = next(iter(loader))

        self.assertEqual(boards.shape, (4, 67, 8, 8))
        self.assertEqual(moves.shape, (4,))
        self.assertEqual(outcomes.shape, (4,))

    def test_batch_contents(self) -> None:
        """Verify that batching preserves the original dataset values."""

        loader = LDataLoader(self.dataset, 10, False, num_workers=0)
        boards, moves, outcomes = next(iter(loader))
        expected_boards, expected_moves, expected_outcomes = self.dataset[:]

        self.assertTrue(torch.equal(boards, expected_boards))
        self.assertTrue(torch.equal(moves, expected_moves))
        self.assertTrue(torch.equal(outcomes, expected_outcomes))

    def test_last_batch_size(self) -> None:
        """Verify that the final batch contains remaining examples."""

        loader = LDataLoader(self.dataset, 4, False, num_workers=0)
        batches = list(loader)

        self.assertEqual(len(batches), 3)
        self.assertEqual(batches[0][0].shape[0], 4)
        self.assertEqual(batches[1][0].shape[0], 4)
        self.assertEqual(batches[2][0].shape[0], 2)

    def test_create_workers(self) -> None:
        """Verify that both loaders have the same worker settings."""

        training_dataset = self._create_test_dataset()
        validation_dataset = self._create_test_dataset()

        with patch(
            "danya.training.engine.loader.LDataset",
            side_effect=[training_dataset, validation_dataset],
        ):
            training_loader, validation_loader = LDataLoader.create(num_workers=2)

        self.assertEqual(training_loader.num_workers, 2)
        self.assertEqual(validation_loader.num_workers, 2)
        self.assertTrue(training_loader.persistent_workers)
        self.assertTrue(validation_loader.persistent_workers)
