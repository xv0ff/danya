import json
from bisect import bisect_right
from itertools import accumulate

import torch
from torch.utils.data import Dataset

from levi_roseman.training.builder import TENSORS_PATH, LTrainingChunk

# Maximum number of chunks to keep in memory.
DEFAULT_MAX_CACHE_SIZE = 4


class LDataset(Dataset):
    """Memory-mapped, on-demand dataset for serialized chess chunks."""

    def __init__(self, dataset_name: str, max_cache_size: int = DEFAULT_MAX_CACHE_SIZE) -> None:
        """Initialize the dataset using chunk metadata.

        Args:
            dataset_name: Name of the dataset to load.
            max_cache_size: Maximum number of chunks to cache.
        """

        metadata_path = TENSORS_PATH / "metadata.json"
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)[dataset_name]

        self._chunks = metadata["chunks"]
        self._total_examples = metadata["total_examples"]
        self._chunk_files: list[str] = []
        self._chunk_sizes: list[int] = []

        for chunk in self._chunks:
            self._chunk_files.append(TENSORS_PATH / chunk["file"])
            self._chunk_sizes.append(chunk["examples"])

        self._chunk_ends = list(accumulate(self._chunk_sizes))

        # Keep only the currently accessed chunk.
        self._current_chunk_index: int | None = None
        self._current_chunk: LTrainingChunk | None = None

        if not self._chunk_ends or self._chunk_ends[-1] != self._total_examples:
            raise ValueError("Dataset metadata contains inconsistent example counts.")

    def _load_chunk(self, chunk_index: int) -> LTrainingChunk:
        """Load a chunk into memory if it is not already cached.

        Args:
            chunk_index: Index of the chunk to load.

        Returns:
            The requested chunk's board and label tensors.
        """

        if self._current_chunk_index != chunk_index:
            self._current_chunk_index = chunk_index
            self._current_chunk = torch.load(
                self._chunk_files[chunk_index], "cpu",
                weights_only=True, mmap=True
            )

        return self._current_chunk

    def __getitem__(self, index: int) -> LTrainingChunk:
        """Retrieve a board and its target move by global dataset index.

        Args:
            index: Global index of the requested example.

        Returns:
            A tuple containing the board tensor and target move label.
        """

        if index < 0:
            index += self._total_examples

        if index < 0 or index >= self._total_examples:
            raise IndexError("Dataset index out of range.")

        chunk_index = bisect_right(self._chunk_ends, index)
        chunk_start = 0 if chunk_index == 0 else self._chunk_ends[chunk_index - 1]
        boards, labels = self._load_chunk(chunk_index)
        local_index = index - chunk_start

        return boards[local_index], labels[local_index]

    def __len__(self) -> int:
        return self._total_examples
