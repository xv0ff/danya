from collections.abc import Iterable
from pathlib import Path
from random import Random

import chess.pgn
import torch

from levi_roseman.ingestion.writer import PGN_PATH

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
type TrainingExample = tuple[torch.Tensor, int, float]

# A training dataset is a collection of training examples.
type TrainingDataset = list[TrainingExample]

class DatasetBuilder:
    """Parse PGN games into position tensors and encoded move labels."""

    @staticmethod
    def build(validation_ratio=0.20, seed=67) -> None:
        """Build training and validation datasets from PGN games."""

        games = []

        with PGN_PATH.open("r", encoding="utf-8") as pgn_file:
            while game := chess.pgn.read_game(pgn_file):
                games.append(game)

        Random(seed).shuffle(games)

        split_index = int(len(games) * (1 - validation_ratio))
        training_games = games[:split_index]
        validation_games = games[split_index:]

        DatasetBuilder._write_games(training_games, "training")
        DatasetBuilder._write_games(validation_games, "validation")

    @staticmethod
    def _write_games(games: Iterable[chess.pgn.Game], dataset_name: str) -> None:
        """
        Parse PGN games into training examples and write them to disk in chunks.

        Chunks are written when they reach or exceed MAX_CHUNK_SIZE.
        The final chunk may contain fewer examples.
        """

        batch = 0
        chunks: TrainingDataset = []

        TENSOR_PATH.mkdir(parents=True, exist_ok=True)

        for game in games:
            chunk = DatasetBuilder._parse_game(game)

            if chunk and len(chunks) + len(chunk) > MAX_CHUNK_SIZE:
                DatasetBuilder._write_chunk(chunks, dataset_name, batch)
                chunks.clear()
                batch += 1

            chunks.extend(chunk)

        if chunks:
            DatasetBuilder._write_chunk(chunks, dataset_name, batch)

    @staticmethod
    def _write_chunk(chunk: TrainingDataset, dataset_name: str, batch: int) -> None:
        """Serialize a training dataset chunk to disk."""

        torch.save(chunk, TENSOR_PATH / f"{dataset_name}-{batch:016d}.pt")

    @staticmethod
    def _parse_game(game: chess.pgn.Game) -> TrainingDataset:
        """
        Convert a game's mainline moves into training examples.

        Each training example contains:
        - An 18x8x8 tensor representing the board position.
        - An integer representing the encoded target move.
        - A float representing the normalized halfmove clock.

        Tensor plane encoding:
            0-11: Piece placement (one plane per piece type and color).
            12: Side to move.
            13: White kingside castling rights.
            14: White queenside castling rights.
            15: Black kingside castling rights.
            16: Black queenside castling rights.
            17: En passant target square.

        Only positions where Levi is the side to move are included.
        """

        board = game.board()
        examples: TrainingDataset = []

        if game.headers["White"].lower() == "gothamchess":
            player_color = chess.WHITE
        else:
            player_color = chess.BLACK

        for move in game.mainline_moves():
            if board.turn != player_color:
                board.push(move)
                continue

            tensor = torch.zeros((18, 8, 8), dtype=torch.float32)
            move_id = DatasetBuilder._parse_move(move.uci())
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

    @staticmethod
    def _parse_move(move: str) -> int:
        """Encode a UCI move into a unique integer."""

        x1, y1 = move[0], move[1]
        xy1 = ((int(y1) - 1) << 3) + (ord(x1) - ord("a"))
        x2, y2 = move[2], move[3]
        xy2 = ((int(y2) - 1) << 3) + (ord(x2) - ord("a"))

        return ((xy2 << 6) + xy1) * 5 + (PIECE_PROMOTION_MAP[move[4]] if len(move) == 5 else 0)
