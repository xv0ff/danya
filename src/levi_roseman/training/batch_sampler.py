from collections.abc import Iterator
from math import ceil

import torch
from torch.utils.data import Sampler

from levi_roseman.training.dataset import LDataset

# Default number of batches per block.
DEFAULT_BLOCK_BATCHES = 8


class LBatchSampler(Sampler[list[int]]):
    """
    Generate batches with chunk-locality by shuffling chunks, blocks,
    and batches while preserving contiguous sample order within each batch.
    """

    def __init__(self, dataset: LDataset, batch_size: int, shuffle: bool = True) -> None:
        """Initialize a sampler that keeps batches within chunk-local blocks."""

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than 0.")

        self._dataset = dataset
        self._batch_size = batch_size
        self._block_size = batch_size * DEFAULT_BLOCK_BATCHES
        self._shuffle = shuffle

    def __iter__(self) -> Iterator[list[int]]:
        """Yield shuffled, chunk-local batches for one epoch."""

        # Randomize the order in which chunks are processed.
        chunk_order = (
            torch.randperm(len(self._dataset._chunk_sizes)).tolist()
            if self._shuffle
            else range(len(self._dataset._chunk_sizes))
        )

        # Calculate the starting global index of each chunk.
        chunk_starts = [0]
        for size in self._dataset._chunk_sizes:
            chunk_starts.append(chunk_starts[-1] + size)

        for chunk_index in chunk_order:
            chunk_size = self._dataset._chunk_sizes[chunk_index]
            chunk_start = chunk_starts[chunk_index]
            block_count = ceil(chunk_size / self._block_size)
            
            # Determine how many batches fit inside the current block.
            block_order = (
                torch.randperm(block_count).tolist()
                if self._shuffle
                else range(block_count)
            )

            for block_index in block_order:
                block_start = block_index * self._block_size
                block_end = min(block_start + self._block_size, chunk_size)
                batch_count = ceil((block_end - block_start) / self._batch_size)

                # Randomize batch order without breaking contiguous examples within batches.
                batch_order = (
                    torch.randperm(batch_count).tolist()
                    if self._shuffle
                    else range(batch_count)
                )

                for batch_index in batch_order:
                    batch_start = block_start + batch_index * self._batch_size
                    batch_end = min(batch_start + self._batch_size, block_end)
                    yield list(range(chunk_start + batch_start, chunk_start + batch_end))

    def __len__(self) -> int:
        return sum(
            ceil(size / self._batch_size)
            for size in self._dataset._chunk_sizes
        )
