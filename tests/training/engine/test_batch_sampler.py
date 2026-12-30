from unittest import TestCase

import torch

from danya.training.engine.batch_sampler import LBatchSampler


class StubDataset:
    """Minimal dataset stub exposing chunk sizes to the batch sampler."""

    def __init__(self, chunk_sizes: list[int]) -> None:
        """Initialize stub dataset chunk sizes."""

        self._chunk_sizes = chunk_sizes


class TestLBatchSampler(TestCase):
    """Tests for chunk-aware batch sampling behavior."""

    def test_sequential_batches_are_chunk_local_and_cover_dataset(self) -> None:
        """Verify sequential batches stay within chunks and cover every index."""

        sampler = LBatchSampler(StubDataset([5, 3, 4]), 2, False)
        batches = list(sampler)
        indices = [index for batch in batches for index in batch]

        self.assertEqual(len(sampler), 7)
        self.assertEqual(batches, [[0, 1], [2, 3], [4], [5, 6], [7], [8, 9], [10, 11]])
        self.assertCountEqual(indices, range(12))

    def test_shuffled_batches_are_chunk_local_and_cover_dataset(self) -> None:
        """Verify shuffled batches stay within chunks and cover every index."""

        sampler = LBatchSampler(StubDataset([5, 3, 4]), 3, True)
        batches = list(sampler)
        chunk_ranges = ((0, 5), (5, 8), (8, 12))

        for batch in batches:
            contained_in_chunk = [
                all(start <= index < end for index in batch)
                for start, end in chunk_ranges
            ]

            self.assertEqual(sum(contained_in_chunk), 1, f"Batch {batch} crosses chunk boundaries")

        indices = [index for batch in batches for index in batch]
    
        self.assertCountEqual(indices, range(12))
        self.assertEqual(len(indices), 12)

    def test_shuffled_batches_preserve_contiguous_examples(self) -> None:
        """Verify batches are shuffled without splitting them."""

        torch.manual_seed(67)

        sampler = LBatchSampler(StubDataset([12]), 2, True)
        batches = list(sampler)
        indices = [index for batch in batches for index in batch]

        self.assertNotEqual(indices, list(range(12)))
        self.assertCountEqual(indices, range(12))

        for batch in batches:
            self.assertEqual(batch[1] - batch[0], 1)

    def test_batch_size_must_be_positive(self) -> None:
        """Verify non-positive batch sizes are rejected."""

        for batch_size in (0, -1):
            with self.subTest(batch_size=batch_size), self.assertRaises(ValueError):
                LBatchSampler(StubDataset([5]), batch_size)

    def test_length_uses_partial_final_chunks(self) -> None:
        """Verify length includes partial batches at the end of chunks."""

        sampler = LBatchSampler(StubDataset([5, 3, 4]), 2, False)

        self.assertEqual(len(sampler), 7)

    def test_fixed_seed_reproduces_shuffled_batches(self) -> None:
        """Verify a fixed torch seed reproduces shuffled batches."""

        torch.manual_seed(67)
        first = list(LBatchSampler(StubDataset([5, 3, 4]), 2, True))

        torch.manual_seed(67)
        second = list(LBatchSampler(StubDataset([5, 3, 4]), 2, True))

        self.assertEqual(first, second)
