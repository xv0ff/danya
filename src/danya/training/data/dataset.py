import json
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate, pairwise

import torch
from torch.utils.data import Dataset

from danya.config import TENSORS_METADATA_FILENAME, TENSORS_PATH
from danya.training.data.builder import LTrainingChunk


class LDataset(Dataset):
    """Memory-mapped, on-demand dataset for serialized chess chunks."""

    def __init__(self, dataset_name: str) -> None:
        """
        Initialize the dataset using chunk metadata.

        Args:
            dataset_name: Name of the dataset to load.
            max_cache_size: Maximum number of chunks to cache.
        """

        metadata_path = TENSORS_PATH / TENSORS_METADATA_FILENAME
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

    def __getitem__(self, index: int) -> LTrainingChunk:
        """
        Retrieve a board and its target move by global dataset index.

        Args:
            index: Global index of the requested example.

        Returns:
            A tuple containing the board, move label, and outcome label.
        """

        if index < 0:
            index += self._total_examples

        if index < 0 or index >= self._total_examples:
            raise IndexError("Dataset index out of range.")

        chunk_index = bisect_right(self._chunk_ends, index)
        chunk_start = 0 if chunk_index == 0 else self._chunk_ends[chunk_index - 1]
        boards, labels, outcomes = self._load_chunk(chunk_index)
        local_index = index - chunk_start

        return boards[local_index], labels[local_index], outcomes[local_index]

    def __getitems__(self, indices: list[int]) -> list[LTrainingChunk]:
        """
        Retrieve a board and its target labels by global dataset index.

        Args:
            index: Global index of the requested example.

        Returns:
            Board, move-label, and outcome-label tuples in the requested order.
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
                boards, labels, outcomes = self._load_chunk(chunk_index)
                batch_boards = boards[local_start:local_end]
                batch_labels = labels[local_start:local_end]
                batch_outcomes = outcomes[local_start:local_end]
                return list(zip(batch_boards, batch_labels, batch_outcomes))

        # Group remaining indices by chunk to minimize chunk-loading operations.
        examples: list[LTrainingChunk | None] = [None] * len(indices)
        groups: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)

        for position, index in enumerate(normalized_indices):
            chunk_index = bisect_right(self._chunk_ends, index)
            chunk_start = (0 if chunk_index == 0 else self._chunk_ends[chunk_index - 1])
            groups[chunk_index].append((position, index - chunk_start))

        # Retrieve examples chunk by chunk while preserving their original positions.
        for chunk_index, positions_and_indices in groups.items():
            boards, labels, outcomes = self._load_chunk(chunk_index)

            for position, local_index in positions_and_indices:
                examples[position] = (
                    boards[local_index],
                    labels[local_index],
                    outcomes[local_index],
                )

        if any(example is None for example in examples):
            raise RuntimeError("Failed to retrieve one or more dataset examples.")

        return examples

    def __len__(self) -> int:
        return self._total_examples
