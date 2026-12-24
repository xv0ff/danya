from collections.abc import Iterable
from pathlib import Path
from random import Random

import chess.pgn
import torch

from levi_roseman.ingestion.writer import PGN_PATH
from levi_roseman.training.move_encoder import MoveEncoder

# Maximum number of training examples to store in a single chunk.
MAX_CHUNK_SIZE = 100_000

# Directory where serialized position tensors and move labels will be stored.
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

# Maps promotion pieces to integer values.
# Zero is reserved for moves without promotion.
PIECE_PROMOTION_MAP = {
    "n": 1,
    "b": 2,
    "r": 3,
    "q": 4
}

# A training example consists of a board position and its corresponding move label.
type LTrainingExample = tuple[torch.Tensor, int, float]

# A training dataset is a collection of training examples.
type LTrainingDataset = list[LTrainingExample]

class LDatasetBuilder:
    """Build training and validation datasets from PGN chess games."""

    @classmethod
    def build(cls, validation_ratio=0.20, seed=67) -> None:
        """
        Build training and validation datasets from PGN games.

        Args:
            validation_ratio: Fraction of games reserved for validation.
            seed: Random seed for reproducible dataset splitting.

        The resulting chunks are saved to TENSOR_PATH.
        """

        games = []

        with PGN_PATH.open("r", encoding="utf-8") as pgn_file:
            while game := chess.pgn.read_game(pgn_file):
                games.append(game)

        Random(seed).shuffle(games)

        split_index = int(len(games) * (1 - validation_ratio))
        training_games = games[:split_index]
        validation_games = games[split_index:]

        cls._write_games(training_games, "training")
        cls._write_games(validation_games, "validation")

    @classmethod
    def _write_games(cls, games: Iterable[chess.pgn.Game], dataset_name: str) -> None:
        """
        Convert PGN games into training examples and save them in chunks.

        Args:
            games: PGN games to parse.
            dataset_name: Prefix used for the output filenames.
        """

        batch = 0
        chunks: LTrainingDataset = []

        TENSOR_PATH.mkdir(parents=True, exist_ok=True)

        for game in games:
            chunk = cls._parse_game(game)

            if chunk and len(chunks) + len(chunk) > MAX_CHUNK_SIZE:
                cls._write_chunk(chunks, dataset_name, batch)
                chunks.clear()
                batch += 1

            chunks.extend(chunk)

        if chunks:
            cls._write_chunk(chunks, dataset_name, batch)

    @staticmethod
    def _write_chunk(chunk: LTrainingDataset, dataset_name: str, batch: int) -> None:
        """Serialize a dataset chunk to a PyTorch file."""

        torch.save(chunk, TENSOR_PATH / f"{dataset_name}-{batch:016d}.pt")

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
        else:
            player_color = chess.BLACK

        for move in game.mainline_moves():
            if board.turn != player_color:
                board.push(move)
                continue

            tensor = torch.zeros((18, 8, 8), dtype=torch.float32)
            move_id = MoveEncoder.encode(move.uci(), board)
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
