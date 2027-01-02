import json
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate, pairwise
from pathlib import Path

import torch
from torch.utils.data import Dataset

from danya.config import PATH_TENSORS_DIR, PATH_TENSORS_METADATA_FILE
from danya.training.data.builder import LTrainingChunk

# A training sample contains an encoded board and its associated targets.
type LTrainingSample = tuple[torch.Tensor, LTrainingChunk]


class LDataset(Dataset):
    """Memory-mapped, on-demand dataset for serialized chess chunks."""

    def __init__(self, dataset_name: str) -> None:
        """
        Initialize the dataset using chunk metadata.

        Args:
            dataset_name: Name of the dataset to load.
        """

        with PATH_TENSORS_METADATA_FILE.open("r", encoding="utf-8") as file:
            metadata = json.load(file)[dataset_name]

        self._chunks = metadata["chunks"]
        self._total_examples = metadata["total_examples"]
        self._chunk_files: list[Path] = []
        self._chunk_sizes: list[int] = []

        for chunk in self._chunks:
            self._chunk_files.append(PATH_TENSORS_DIR / chunk["file"])
            self._chunk_sizes.append(chunk["examples"])

        self._chunk_ends = list(accumulate(self._chunk_sizes))

        # Keep only the currently accessed chunk.
        self._current_chunk_index: int | None = None
        self._current_chunk: LTrainingChunk | None = None

        if not self._chunk_ends or self._chunk_ends[-1] != self._total_examples:
            raise ValueError("Dataset metadata contains inconsistent example counts.")

    def _load_chunk(self, chunk_index: int) -> LTrainingChunk:
        """
        Load a chunk into memory if it is not already cached.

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

    def __getitem__(self, index: int) -> LTrainingSample:
        """
        Retrieve a board and its target move by global dataset index.

        Args:
            index: Global index of the requested example.

        Returns:
            The encoded board and a mapping of its training targets.
        """

        if index < 0:
            index += self._total_examples

        if index < 0 or index >= self._total_examples:
            raise IndexError("Dataset index out of range.")

        chunk_index = bisect_right(self._chunk_ends, index)
        chunk_start = 0 if chunk_index == 0 else self._chunk_ends[chunk_index - 1]
        chunk = self._load_chunk(chunk_index)
        local_index = index - chunk_start

        return self._example(chunk, local_index)

    def __getitems__(self, indices: list[int]) -> list[LTrainingSample]:
        """
        Retrieve a board and its target labels by global dataset index.

        Args:
            index: Global index of the requested example.

        Returns:
            Board and target mappings in the requested order.
        """

        if not indices:
            return []

        normalized_indices = [
            index + self._total_examples
            if index < 0 else index
            for index in indices
        ]

        # Retrieve contiguous examples with a single tensor slice when possible.
        if any(
            index < 0 or index >= self._total_examples
            for index in normalized_indices
        ):
            raise IndexError("Dataset index out of range")

        is_contiguous = all(
            next_index == index + 1
            for index, next_index in pairwise(normalized_indices)
        )

        if is_contiguous:
            chunk_index = bisect_right(self._chunk_ends, normalized_indices[0])
            chunk_start = 0 if chunk_index == 0 else self._chunk_ends[chunk_index - 1]

            local_start = normalized_indices[0] - chunk_start
            local_end = local_start + len(normalized_indices)

            # Use the fast path only when the entire batch belongs to one chunk.
            if local_start >= 0 and local_end <= self._chunk_sizes[chunk_index]:
                chunk = self._load_chunk(chunk_index)
                batch_chunk = {
                    name: tensor[local_start:local_end]
                    for name, tensor in chunk.items()
                }
                return [
                    self._example(batch_chunk, index)
                    for index in range(len(indices))
                ]

        # Group remaining indices by chunk to minimize chunk-loading operations.
        examples: list[LTrainingSample | None] = [None] * len(indices)
        groups: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)

        for position, index in enumerate(normalized_indices):
            chunk_index = bisect_right(self._chunk_ends, index)
            chunk_start = (0 if chunk_index == 0 else self._chunk_ends[chunk_index - 1])
            groups[chunk_index].append((position, index - chunk_start))

        # Retrieve examples chunk by chunk while preserving their original positions.
        for chunk_index, positions_and_indices in groups.items():
            chunk = self._load_chunk(chunk_index)

            for position, local_index in positions_and_indices:
                examples[position] = self._example(chunk, local_index)

        if any(example is None for example in examples):
            raise RuntimeError("Failed to retrieve one or more dataset examples.")

        return examples

    @staticmethod
    def _example(chunk: LTrainingChunk, index: int) -> LTrainingSample:
        """Extract a single training example from a chunk at the given index.

        Args:
            chunk: Training chunk containing board tensors and target tensors.
            index: Index of the example to extract.

        Returns:
            A training sample containing the board and its associated targets.
        """

        return (
            chunk["boards"][index],
            {
                name: tensor[index]
                for name, tensor in chunk.items()
                if name != "boards"
            }
        )

    def __len__(self) -> int:
        return self._total_examples
