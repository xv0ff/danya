
import json
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import Dataset

from levi_roseman.training.builder import TENSORS_PATH, LTrainingChunk, LTrainingExample

# Maximum number of chunks to keep in memory.
MAX_CACHE_SIZE = 4


class LDataset(Dataset):
    """
    PyTorch dataset for loading serialized chess training examples.

    Uses metadata to map global dataset indices to individual chunk files.
    Chunks are loaded on demand and stored in an LRU cache to avoid
    repeatedly reading the same files from disk.
    """

    def __init__(self, dataset_name: str):
        """
        Initialize the dataset.

        Args:
            dataset_name: Name of the dataset to load (e.g. "training"
                or "validation").
        """

        self._dataset_name = dataset_name
        self._cache: OrderedDict[int, LTrainingChunk] = OrderedDict()
        self._load_metadata()

    def _load_metadata(self) -> None:
        """Load dataset metadata and calculate cumulative chunk sizes."""

        metadata_path = TENSORS_PATH / "metadata.json"

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)[self._dataset_name]

        self._files: list[Path] = []
        self._cumulative_sizes: list[int] = []
        self._total_examples: int = metadata["total_examples"]

        total = 0

        for chunk in metadata["chunks"]:
            total += chunk["examples"]
            self._files.append(TENSORS_PATH / chunk["file"])
            self._cumulative_sizes.append(total)

        if total != self._total_examples:
            raise ValueError("Dataset metadata contains inconsistent example counts.")

    def __getitem__(self, index: int) -> LTrainingExample:
        """
        Retrieve a training example by its global dataset index.

        Args:
            index: Index of the example in the complete dataset.

        Returns:
            A board tensor and its encoded move ID.
        """

        if index < 0:
            index += self._total_examples

        if index < 0 or index >= self._total_examples:
            raise IndexError("Dataset index out of range.")

        chunk_index = bisect_right(self._cumulative_sizes, index)
        previous_size = self._cumulative_sizes[chunk_index - 1] if chunk_index > 0 else 0

        local_index = index - previous_size

        if chunk_index in self._cache:
            self._cache.move_to_end(chunk_index)
        else:
            self._cache[chunk_index] = torch.load(
                self._files[chunk_index],
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )

            if len(self._cache) > MAX_CACHE_SIZE:
                self._cache.popitem(last=False)

        boards, labels = self._cache[chunk_index]

        return boards[local_index], labels[local_index]

    def __len__(self) -> int:
        """Return the total number of examples in the dataset."""

        return self._total_examples
