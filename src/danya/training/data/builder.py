import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch
from numpy.random import default_rng

from danya.config import (
    DATA_WORKER_COUNT,
    DATASET_MAX_CHUNK_SIZE,
    DATASET_SPLIT_SEED,
    DATASET_TRAINING_SPLIT,
    DATASET_VALIDATION_RATIO,
    DATASET_VALIDATION_SPLIT,
    PATH_RAW_PGNS_DIR,
    PATH_TENSORS_DIR,
    PATH_TENSORS_METADATA_FILE,
)
from danya.ingestion.writer import PATH_RAW_PGNS_METADATA_FILE
from danya.training.data.board_analyzer import LBoardAnalyzer, LTrainingTargets
from danya.training.data.board_tensor import LBoardTensor

# A training chunk contains batched tensors for board positions and their training targets.
type LTrainingChunk = dict[str, torch.Tensor]

# A training example consists of a board position and its associated training targets.
type LTrainingExample = tuple[chess.Board, LTrainingTargets]

# Maps each training target to its per-example shape and storage dtype.
BUFFER_SPECS = {
    "boards": ((67, 8, 8), np.uint8),
    "policy": ((), np.uint16),
    "value": ((), np.int8),
    "moved_piece": ((), np.uint8),
    "captured_piece": ((), np.uint8),
    "gives_check": ((), np.bool_),
    "from_square": ((), np.uint8),
    "to_square": ((), np.uint8),
    "legal_moves": ((4672,), np.uint8),
    "attacked_squares": ((2, 8, 8), np.uint8),
    "defended_squares": ((2, 8, 8), np.uint8),
    "is_pinned": ((2, 8, 8), np.uint8),
    "is_passed_pawn": ((2, 8, 8), np.uint8),
    "material_balance": ((), np.int16),
}


@dataclass(frozen=True)
class LBuildJob:
    """A shard file and the per-game training assignments for its worker."""

    shard_id: int
    pgn_path: Path
    is_training_by_game: tuple[bool, ...]


class LDatasetBuilder:
    """Build training and validation datasets from PGN chess games."""

    def __init__(self, dataset_name: str, shard_id: int) -> None:
        """Initialize a builder for a dataset split and optional shard."""

        self._chunk_file_prefix = f"{dataset_name}-{shard_id}"

        self._batch = 0
        self._count = 0

        self._buffers: dict[str, np.ndarray] | None = None

        self._current_board = LBoardTensor()
        self._metadata = {"total_examples": 0, "chunks": []}

    @classmethod
    def build(
        cls, validation_ratio: float = DATASET_VALIDATION_RATIO, seed: int = DATASET_SPLIT_SEED
    ) -> None:
        """
        Build training and validation datasets from the PGN shard manifest.

        Args:
            validation_ratio: Fraction of games reserved for validation.
            seed: Random seed for reproducible dataset splitting.
        """

        if not 0 < validation_ratio < 1:
            raise ValueError("Validation ratio must be between 0 and 1 exclusive.")

        with PATH_RAW_PGNS_METADATA_FILE.open("r", encoding="utf-8") as pgn_metadata_file:
            pgn_metadata = json.load(pgn_metadata_file)

        if pgn_metadata["total_games"] < 2:
            raise ValueError("Must have at least 2 games.")

        indices = list(range(pgn_metadata["total_games"]))
        default_rng(seed).shuffle(indices)
        split_index = int(pgn_metadata["total_games"] * validation_ratio)
        training_indices = set(indices[split_index:])

        jobs: list[LBuildJob] = []

        for shard_id, shard in enumerate(pgn_metadata["shards"]):
            start = shard["start_index"]
            count = shard["game_count"]
            shard_path = PATH_RAW_PGNS_DIR / shard["file"]

            jobs.append(
                LBuildJob(
                    shard_id,
                    shard_path,
                    tuple(
                        start + local_index in training_indices
                        for local_index in range(count)
                    ),
                )
            )

        PATH_TENSORS_DIR.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=DATA_WORKER_COUNT) as pool:
            results = list(pool.map(cls._build_shard, jobs))

        cls._write_shard_metadata(results)

    @classmethod
    def _build_shard(cls, job: LBuildJob) -> dict[str, dict]:
        """
        Build both dataset splits from one PGN shard.

        Args:
            job: Shard path and split assignment for each game in that shard.

        Returns:
            Training and validation chunk metadata produced from the shard.
        """

        training_builder = cls(DATASET_TRAINING_SPLIT, str(job.shard_id))
        validation_builder = cls(DATASET_VALIDATION_SPLIT, str(job.shard_id))

        with job.pgn_path.open("r", encoding="utf-8") as pgn_file:
            for is_training in job.is_training_by_game:
                game = chess.pgn.read_game(pgn_file)

                if game is None:
                    raise ValueError(f"Unexpected end of shard: {job.pgn_path}.")

                builder = training_builder if is_training else validation_builder
                builder._write_game(game)

        training_builder._flush_chunk()
        validation_builder._flush_chunk()

        return {
            DATASET_TRAINING_SPLIT: training_builder._metadata,
            DATASET_VALIDATION_SPLIT: validation_builder._metadata,
        }

    @staticmethod
    def _write_shard_metadata(shard_results: list[dict[str, dict]]) -> None:
        """
        Combine worker results and write the dataset manifest once.

        Args:
            shard_results: Metadata returned by each worker describing its
                completed dataset shard.
        """

        combined = {
            DATASET_TRAINING_SPLIT: {"total_examples": 0, "chunks": []},
            DATASET_VALIDATION_SPLIT: {"total_examples": 0, "chunks": []},
        }

        for result in shard_results:
            for dataset_name, metadata in result.items():
                combined[dataset_name]["total_examples"] += metadata["total_examples"]
                combined[dataset_name]["chunks"].extend(metadata["chunks"])

        PATH_TENSORS_DIR.mkdir(parents=True, exist_ok=True)
        with PATH_TENSORS_METADATA_FILE.open("w", encoding="utf-8") as file:
            json.dump(combined, file)

    def _write_game(self, game: chess.pgn.Game) -> None:
        """
        Convert a game's positions into training examples and append them to chunk storage.

        Args:
            game: Chess game to convert into training examples.
        """

        board = game.board()
        self._current_board.initialize(board)

        result = game.headers.get("Result", "")
        white = game.headers.get("White", "").lower()
        black = game.headers.get("Black", "").lower()

        if white == "danielnaroditsky":
            player_color = chess.WHITE
        elif black == "danielnaroditsky":
            player_color = chess.BLACK
        else:
            raise ValueError("Invalid PGN.")

        if result == "*":
            return
        elif result == "1-0":
            outcome = 1 if player_color == chess.WHITE else -1
        elif result == "0-1":
            outcome = -1 if player_color == chess.WHITE else 1
        elif result == "1/2-1/2":
            outcome = 0
        else:
            raise ValueError("Invalid PGN.")

        for move in game.mainline_moves():
            if board.turn == player_color:
                targets = LBoardAnalyzer(board).export(move, outcome)

                self._ensure_buffers()
                self._write_buffers(board, targets)
                self._count += 1

                if self._count == DATASET_MAX_CHUNK_SIZE:
                    self._flush_chunk()

            self._current_board.advance(board, move)
            board.push(move)

    def _flush_chunk(self) -> None:
        """Save the current tensor chunk and update this shard's metadata."""

        if self._count == 0:
            return

        assert self._buffers is not None

        filename = f"{self._chunk_file_prefix}-{self._batch:016d}.pt"
        filepath = PATH_TENSORS_DIR / filename

        chunk: LTrainingChunk = {
            key: torch.from_numpy(array[: self._count])
            for key, array in self._buffers.items()
        }

        torch.save(chunk, filepath)

        self._metadata["total_examples"] += self._count
        self._metadata["chunks"].append({"file": filename, "examples": self._count})

        self._count = 0
        self._batch += 1

    def _write_buffers(self, board: chess.Board, targets: LTrainingTargets) -> None:
        """
        Write the board and training targets into the current chunk.

        Args:
            board: Current chess position.
            targets: Training targets extracted from the position.
        """

        self._current_board.export(board, self._buffers["boards"][self._count])

        for target in targets:
            self._buffers[target][self._count] = targets[target]

    def _ensure_buffers(self) -> None:
        """Lazily allocate the NumPy arrays used to stage a chunk."""

        if self._buffers is None:
            self._buffers = {
                key: np.empty((DATASET_MAX_CHUNK_SIZE, *shape), dtype)
                for key, (shape, dtype) in BUFFER_SPECS.items()
            }
