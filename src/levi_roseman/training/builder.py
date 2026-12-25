import json
from collections.abc import Iterable
from pathlib import Path
from random import Random

import chess.pgn
import torch

from levi_roseman.ingestion.writer import PGN_PATH
from levi_roseman.training.move_encoder import MoveEncoder

# Maximum number of training examples to store in a single chunk.
MAX_CHUNK_SIZE = 100_000

# Directory where serialized position tensors and move labels are stored.
TENSOR_PATH = Path("data/tensors")

# Maps each piece symbol to its corresponding tensor layer.
# Uppercase symbols represent white pieces; lowercase symbols represent black pieces.
PIECE_LAYER_MAP = {
    "P": 0,
    "N": 1,
    "B": 2,
    "R": 3,
    "Q": 4,
    "K": 5,
    "p": 6,
    "n": 7,
    "b": 8,
    "r": 9,
    "q": 10,
    "k": 11
}

# A training example consists of a board position, its encoded move label,
# and its normalized halfmove clock.
type LTrainingExample = tuple[torch.Tensor, int, float]

# A training dataset is a collection of training examples.
type LTrainingDataset = list[LTrainingExample]


class LDatasetBuilder:
    """Build training and validation datasets from PGN chess games."""

    def __init__(self, dataset_name: str) -> None:
        """Initialize a builder for a particular dataset split."""

        self._dataset_name = dataset_name
        self._batch = 0
        self._chunks: LTrainingDataset = []
        self._metadata = {"total_examples": 0, "chunks": []}

    @classmethod
    def build(cls, validation_ratio: float = 0.20, seed: int = 67) -> None:
        """
        Build training and validation datasets from PGN games.

        Args:
            validation_ratio: Fraction of games reserved for validation.
            seed: Random seed for reproducible dataset splitting.

        The resulting chunks are saved to TENSOR_PATH.
        """

        if not 0 < validation_ratio < 1:
            raise ValueError("Validation ratio must be between 0 and 1 exclusive.")

        games = []

        with PGN_PATH.open("r", encoding="utf-8") as pgn_file:
            while game := chess.pgn.read_game(pgn_file):
                games.append(game)

        if len(games) < 2:
            raise ValueError("Must have at least 2 games.")

        Random(seed).shuffle(games)

        split_index = int(len(games) * (1 - validation_ratio))
        training_games = games[:split_index]
        validation_games = games[split_index:]

        cls("training").write_games(training_games)
        cls("validation").write_games(validation_games)

    def write_games(self, games: Iterable[chess.pgn.Game]) -> None:
        """
        Convert PGN games into training examples and save them in chunks.

        Args:
            games: PGN games to parse.
        """

        TENSOR_PATH.mkdir(parents=True, exist_ok=True)

        for game in games:
            examples = self._parse_game(game)
            offset = 0

            while offset < len(examples):
                available = MAX_CHUNK_SIZE - len(self._chunks)
                chunk = examples[offset:offset + available]

                self._chunks.extend(chunk)
                offset += len(chunk)

                if len(self._chunks) == MAX_CHUNK_SIZE:
                    self._flush_chunk()

        if self._chunks:
            self._flush_chunk()

        self._write_metadata()

    def _flush_chunk(self) -> None:
        """Serialize the current chunk and update its metadata."""

        filename = f"{self._dataset_name}-{self._batch:016d}.pt"
        torch.save(self._chunks, TENSOR_PATH / filename)

        example_count = len(self._chunks)

        self._metadata["total_examples"] += example_count
        self._metadata["chunks"].append({"file": filename, "examples": example_count})

        self._chunks.clear()
        self._batch += 1

    def _write_metadata(self) -> None:
        """Update the metadata file with information about this dataset split."""

        metadata_path = TENSOR_PATH / "metadata.json"

        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        else:
            metadata = {}

        metadata[self._dataset_name] = self._metadata

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

    @staticmethod
    def _parse_game(game: chess.pgn.Game) -> LTrainingDataset:
        """
        Convert a game's mainline moves into board tensors and encoded move labels.

        Each training example contains:
            - An 18x8x8 float tensor representing the board position.
            - An integer representing the encoded target move.
            - A float representing the normalized halfmove clock.

        Tensor planes:
            0-11: Piece placement, one plane per piece type and color.
            12: Side to move.
            13-16: Castling rights (White kingside, White queenside,
                Black kingside, Black queenside).
            17: En passant target square.

        Only positions where Levi is the side to move are included.

        Args:
            game: PGN game to convert.

        Returns:
            A list of training examples containing the board tensor,
            encoded move label, and normalized halfmove clock.
        """

        board = game.board()
        examples: LTrainingDataset = []

        if game.headers["White"].lower() == "gothamchess":
            player_color = chess.WHITE
        elif game.headers["Black"].lower() == "gothamchess":
            player_color = chess.BLACK
        else:
            raise ValueError("Invalid PGN.")

        for move in game.mainline_moves():
            if board.turn != player_color:
                board.push(move)
                continue

            tensor = torch.zeros((18, 8, 8), dtype=torch.float32)
            move_id = MoveEncoder.encode(move, board)
            halfmove_clock = min(board.halfmove_clock, 100) / 100

            for square, piece in board.piece_map().items():
                y = 7 - chess.square_rank(square)
                x = chess.square_file(square)
                layer = PIECE_LAYER_MAP[piece.symbol()]
                tensor[layer, y, x] = 1

            tensor[12].fill_(board.turn)
            tensor[13].fill_(board.has_kingside_castling_rights(chess.WHITE))
            tensor[14].fill_(board.has_queenside_castling_rights(chess.WHITE))
            tensor[15].fill_(board.has_kingside_castling_rights(chess.BLACK))
            tensor[16].fill_(board.has_queenside_castling_rights(chess.BLACK))

            if board.ep_square is not None:
                ep_y = 7 - chess.square_rank(board.ep_square)
                ep_x = chess.square_file(board.ep_square)
                tensor[17, ep_y, ep_x] = 1

            examples.append((tensor, move_id, halfmove_clock))
            board.push(move)

        return examples
