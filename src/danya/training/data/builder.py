import json

import chess
import chess.pgn
import numpy as np
import torch
from numpy.random import default_rng

from danya.config import (
    DATASET_SEED,
    MAX_CHUNK_SIZE,
    TENSORS_METADATA_FILENAME,
    TENSORS_PATH,
    TRAINING_SPLIT,
    VALIDATION_RATIO,
    VALIDATION_SPLIT,
)
from danya.ingestion.writer import PGN_METADATA_PATH, PGN_PATH
from danya.training.data.board_tensor import BoardTensor
from danya.training.data.move_encoder import MoveEncoder

# A training example consists of a board, encoded move, and game outcome.
type LTrainingExample = tuple[chess.Board, int, float]

# A training chunk consists of board tensors, move labels, and outcome labels.
type LTrainingChunk = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class LDatasetBuilder:
    """Build training and validation datasets from PGN chess games."""

    def __init__(self, dataset_name: str) -> None:
        """Initialize a builder for a particular dataset split."""

        self._dataset_name = dataset_name
        self._batch = 0
        self._count = 0

        self._boards: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        self._outcomes: np.ndarray | None = None

        self._current_board = BoardTensor()
        self._metadata = {"total_examples": 0, "chunks": []}

    @classmethod
    def build(
        cls,
        validation_ratio: float = VALIDATION_RATIO,
        seed: int = DATASET_SEED,
    ) -> None:
        """
        Build training and validation datasets from PGN games.

        Args:
            validation_ratio: Fraction of games reserved for validation.
            seed: Random seed for reproducible dataset splitting.
        """

        if not 0 < validation_ratio < 1:
            raise ValueError("Validation ratio must be between 0 and 1 exclusive.")

        with PGN_METADATA_PATH.open("r", encoding="utf-8") as pgn_metadata_file:
            total_games = json.load(pgn_metadata_file)["total_games"]

        if total_games < 2:
            raise ValueError("Must have at least 2 games.")

        indices = list(range(total_games))
        default_rng(seed).shuffle(indices)
        split_index = int(total_games * validation_ratio)
        training_indices = set(indices[split_index:])

        training_builder = cls(TRAINING_SPLIT)
        validation_builder = cls(VALIDATION_SPLIT)

        TENSORS_PATH.mkdir(parents=True, exist_ok=True)

        with PGN_PATH.open("r", encoding="utf-8") as pgn_file:
            for index in range(total_games):
                game = chess.pgn.read_game(pgn_file)

                if game is None:
                    raise ValueError("Unexpected end of PGN file.")

                builder = (
                    training_builder
                    if index in training_indices
                    else validation_builder
                )

                builder._write_game(game)

        training_builder._finish()
        validation_builder._finish()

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

        if white == "gothamchess":
            player_color = chess.WHITE
        elif black == "gothamchess":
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
                self._ensure_buffers()

                self._current_board.export(board, self._boards[self._count])
                self._labels[self._count] = MoveEncoder.encode(move, board)
                self._outcomes[self._count] = outcome
                self._count += 1

                if self._count == MAX_CHUNK_SIZE:
                    self._flush_chunk()
            
            self._current_board.advance(board, move)
            board.push(move)

    def _flush_chunk(self) -> None:
        """Serialize the current chunk and update its metadata."""

        if self._count == 0:
            return

        assert self._boards is not None
        assert self._labels is not None
        assert self._outcomes is not None

        filename = f"{self._dataset_name}-{self._batch:016d}.pt"
        filepath = TENSORS_PATH / filename

        boards = torch.from_numpy(self._boards[:self._count])
        labels = torch.from_numpy(self._labels[:self._count])
        outcomes = torch.from_numpy(self._outcomes[:self._count])

        torch.save((boards, labels, outcomes), filepath)

        self._metadata["total_examples"] += self._count
        self._metadata["chunks"].append({"file": filename, "examples": self._count})

        self._count = 0
        self._batch += 1

    def _write_metadata(self) -> None:
        """Update the metadata file with information about this dataset split."""

        TENSORS_PATH.mkdir(parents=True, exist_ok=True)
        metadata_path = TENSORS_PATH / TENSORS_METADATA_FILENAME

        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        else:
            metadata = {}

        metadata[self._dataset_name] = self._metadata

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file)

    def _ensure_buffers(self) -> None:
        """Lazily allocate the NumPy arrays used to stage a chunk."""

        if self._boards is None:
            self._boards = np.empty(
                (MAX_CHUNK_SIZE, 67, 8, 8),
                dtype=np.uint8,
            )
            self._labels = np.empty(MAX_CHUNK_SIZE, dtype=np.int64)
            self._outcomes = np.empty(MAX_CHUNK_SIZE, dtype=np.int8)

    def _finish(self) -> None:
        """Flush remaining examples and write dataset metadata."""

        self._flush_chunk()
        self._write_metadata()
