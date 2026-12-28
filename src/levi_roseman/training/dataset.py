import json
from bisect import bisect_right
from itertools import accumulate
from collections import OrderedDict

import torch
from torch.utils.data import Dataset

from levi_roseman.training.builder import TENSORS_PATH, LTrainingChunk


# Maximum number of chunks to keep in memory.
DEFAULT_MAX_CACHE_SIZE = 2


class LDataset(Dataset):
    """Memory-mapped, on-demand dataset for serialized chess chunks."""

    def __init__(self, dataset_name: str, max_cache_size: int = DEFAULT_MAX_CACHE_SIZE) -> None:
        metadata_path = TENSORS_PATH / "metadata.json"
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)[dataset_name]

        self._max_cache_size = max_cache_size
        self._chunks = metadata["chunks"]
        self._total_examples = metadata["total_examples"]
        self._files: list[str] = []
        self._chunk_sizes: list[int] = []

        for chunk in self._chunks:
            self._files.append(TENSORS_PATH / chunk["file"])
            self._chunk_sizes.append(chunk["examples"])

        self._chunk_ends = list(accumulate(self._chunk_sizes))
        self._cache: OrderedDict[int, LTrainingChunk] = OrderedDict()

        if not self._chunk_ends or self._chunk_ends[-1] != self._total_examples:
            raise ValueError("Dataset metadata contains inconsistent example counts.")

    def _load_chunk(self, chunk_index: int) -> LTrainingChunk:
        if chunk_index in self._cache:
            self._cache.move_to_end(chunk_index)
            return self._cache[chunk_index]

        self._cache[chunk_index] = torch.load(
            self._files[chunk_index], "cpu",
            weights_only=True, mmap=True
        )

        if len(self._cache) > self._max_cache_size:
            self._cache.popitem(last=False)

        return self._cache[chunk_index]

    def __getitem__(self, index: int):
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
