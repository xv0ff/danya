from collections.abc import Iterator
from math import ceil

import torch
from torch.utils.data import Sampler

from levi_roseman.training.dataset import LDataset


class LBatchSampler(Sampler[list[int]]):
    """Shuffle examples within chunks while keeping batches chunk-local."""

    def __init__(self, dataset: LDataset, batch_size: int, shuffle: bool = True) -> None:
        """Initialize the chunk-aware batch sampler."""

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than 0.")

        self._dataset = dataset
        self._batch_size = batch_size
        self._shuffle = shuffle

    def __iter__(self) -> Iterator[list[int]]:
        # Randomize the order in which chunks are processed.
        chunk_order = (
            torch.randperm(len(self._dataset._chunk_sizes)).tolist()
            if self._shuffle
            else range(len(self._dataset._chunk_sizes))
        )

        # Calculate the starting global dataset index of each chunk.
        chunk_starts: list[int] = [0]
        for size in self._dataset._chunk_sizes:
            chunk_starts.append(chunk_starts[-1] + size)

        for chunk_index in chunk_order:
            chunk_size = self._dataset._chunk_sizes[chunk_index]
            chunk_start = chunk_starts[chunk_index]

            # Shuffle examples within the current chunk independently.
            indices = (
                torch.randperm(chunk_size)
                if self._shuffle
                else torch.arange(chunk_size)
            )

            # Divide the chunk's indices into batches without crossing chunk boundaries.
            for start in range(0, chunk_size, self._batch_size):
                batch = indices[start:start + self._batch_size]
                yield (batch + chunk_start).tolist()

    def __len__(self) -> int:
        return sum(
            ceil(size / self._batch_size)
            for size in self._dataset._chunk_sizes
        )
