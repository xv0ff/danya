import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from random import Random

import chess
import chess.pgn
import torch

from levi_roseman.ingestion.writer import PGN_PATH
from levi_roseman.training.move_encoder import MoveEncoder

# Maximum number of training examples to store in a single chunk.
MAX_CHUNK_SIZE = 100_000

# Directory where serialized position tensors and move labels are stored.
TENSORS_PATH = Path("data/tensors")

# Maps each piece type and color to its corresponding tensor layer.
PIECE_LAYER_MAP = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}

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
        
        # Maintain a rolling history of the 5 most recent positions in the current game.
        self._cache = []
        self._cache_capacity = 5

        # Allocate chunk storage lazily when the first example arrives.
        self._boards: torch.Tensor | None = None
        self._labels: torch.Tensor | None = None
        self._outcomes: torch.Tensor | None = None

        self._metadata = {"total_examples": 0, "chunks": []}

    @classmethod
    def build(cls, validation_ratio: float = 0.20, seed: int = 67) -> None:
        """
        Build training and validation datasets from PGN games.

        Args:
            validation_ratio: Fraction of games reserved for validation.
            seed: Random seed for reproducible dataset splitting.
        """

        if not 0 < validation_ratio < 1:
            raise ValueError("Validation ratio must be between 0 and 1 exclusive.")

        TENSORS_PATH.mkdir(parents=True, exist_ok=True)

        # Count games without retaining their parsed objects.
        game_count = 0

        with PGN_PATH.open("r", encoding="utf-8") as pgn_file:
            while chess.pgn.read_game(pgn_file) is not None:
                game_count += 1

        if game_count < 2:
            raise ValueError("Must have at least 2 games.")

        # Shuffle game indices to preserve reproducible game-level splitting.
        indices = list(range(game_count))
        Random(seed).shuffle(indices)

        split_index = int(game_count * (1 - validation_ratio))
        training_indices = set(indices[:split_index])

        training_builder = cls("training")
        validation_builder = cls("validation")

        # Parse games again and immediately send each to its assigned split.
        with PGN_PATH.open("r", encoding="utf-8") as pgn_file:
            for index in range(game_count):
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

    def write_games(self, games: Iterable[chess.pgn.Game]) -> None:
        """
        Convert games into training examples and save them in chunks.

        Args:
            games: PGN games to parse.
        """

        TENSORS_PATH.mkdir(parents=True, exist_ok=True)

        for game in games:
            self._write_game(game)

        self._finish()

    def _write_game(self, game: chess.pgn.Game) -> None:
        """Convert one game into examples and append them to chunk storage."""

        # Clear the cache for the next game.
        self._cache.clear()

        for board, move_id, outcome in self._parse_game(game):
            if self._boards is None:
                self._boards = torch.empty((MAX_CHUNK_SIZE, 67, 8, 8), dtype=torch.float32)
                self._labels = torch.empty(MAX_CHUNK_SIZE, dtype=torch.long)
                self._outcomes = torch.empty(MAX_CHUNK_SIZE, dtype=torch.float32)

            self._encode_board(board, self._boards[self._count])
            self._labels[self._count] = move_id
            self._outcomes[self._count] = outcome
            self._count += 1

            if self._count == MAX_CHUNK_SIZE:
                self._flush_chunk()

    def _flush_chunk(self) -> None:
        """Serialize the current chunk and update its metadata."""

        if self._count == 0:
            return

        assert self._boards is not None
        assert self._labels is not None
        assert self._outcomes is not None

        filename = f"{self._dataset_name}-{self._batch:016d}.pt"
        filepath = TENSORS_PATH / filename

        # Clone partial chunks so their files don't contain unused storage.
        if self._count == MAX_CHUNK_SIZE:
            boards = self._boards
            labels = self._labels
            outcomes = self._outcomes
        else:
            boards = self._boards[:self._count].clone()
            labels = self._labels[:self._count].clone()
            outcomes = self._outcomes[:self._count].clone()

        torch.save((boards, labels, outcomes), filepath)

        self._metadata["total_examples"] += self._count
        self._metadata["chunks"].append({
            "file": filename,
            "examples": self._count,
        })

        self._count = 0
        self._batch += 1

    def _finish(self) -> None:
        """Flush remaining examples and write dataset metadata."""

        self._flush_chunk()
        self._write_metadata()

    def _write_metadata(self) -> None:
        """Update the metadata file with information about this dataset split."""

        TENSORS_PATH.mkdir(parents=True, exist_ok=True)
        metadata_path = TENSORS_PATH / "metadata.json"

        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        else:
            metadata = {}

        metadata[self._dataset_name] = self._metadata

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

    @staticmethod
    def _parse_game(game: chess.pgn.Game) -> Iterator[LTrainingExample]:
        """
        Yield board positions and encoded moves from a game's mainline.

        Only positions where GothamChess is the side to move are included.

        Args:
            game: PGN game to convert.

        Yields:
            Board positions, encoded move labels, and game outcome targets.
        """

        board = game.board()

        result = game.headers.get("Result")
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
            outcome = 1.0 if player_color == chess.WHITE else 0.0
        elif result == "0-1":
            outcome = 0.0 if player_color == chess.WHITE else 1.0
        elif result == "1/2-1/2":
            outcome = 0.5
        else:
            raise ValueError("Invalid game result.")

        for move in game.mainline_moves():
            if board.turn == player_color:
                move_id = MoveEncoder.encode(move, board)
                yield board, move_id, outcome

            board.push(move)

    def _encode_board(self, board: chess.Board, tensor: torch.Tensor) -> None:
        """
        Encode a chess position and combine it with cached position history.

        The destination contains 60 piece-placement planes from up to five
        chronological positions and 7 metadata planes from the current position.
        Missing historical positions are zero-padded.

        Args:
            board: Current chess position.
            tensor: Preallocated destination tensor with shape (67, 8, 8).
        """

        tensor.zero_()

        # Encode piece placement.
        for piece_type in chess.PIECE_TYPES:
            for color in chess.COLORS:
                layer = PIECE_LAYER_MAP[(piece_type, color)]
                bitboard = board.pieces_mask(piece_type, color)

                while bitboard:
                    square = (bitboard & -bitboard).bit_length() - 1
                    y = 7 - (square >> 3)
                    x = square & 7
                    tensor[layer, y, x] = 1
                    bitboard &= bitboard - 1

        # Encode turn, castling rights, and halfmove clock.
        tensor[60].fill_(board.turn)
        tensor[61].fill_(board.has_kingside_castling_rights(chess.WHITE))
        tensor[62].fill_(board.has_queenside_castling_rights(chess.WHITE))
        tensor[63].fill_(board.has_kingside_castling_rights(chess.BLACK))
        tensor[64].fill_(board.has_queenside_castling_rights(chess.BLACK))
        tensor[65].fill_(min(board.halfmove_clock, 100) / 100)

        # Encode en passant.
        if board.ep_square is not None:
            y = 7 - (board.ep_square >> 3)
            x = board.ep_square & 7
            tensor[66, y, x] = 1

        # Cache the current position's piece-placement planes.
        self._cache.append(tensor[:12].clone())

        if len(self._cache) > self._cache_capacity:
            self._cache.pop(0)

        # Write historical piece-placement planes directly into the destination.
        start = 60 - len(self._cache) * 12

        for index, position in enumerate(self._cache):
            offset = start + index * 12
            tensor[offset:offset + 12].copy_(position)
