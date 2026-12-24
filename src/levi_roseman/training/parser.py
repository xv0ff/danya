from pathlib import Path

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
type TrainingExample = tuple[torch.Tensor, int]

# A training dataset is a collection of training examples.
type TrainingDataset = list[TrainingExample]

class PGNParser:
    """Parse PGN games into position tensors and encoded move labels."""

    @staticmethod
    def write_games() -> None:
        """
        Parse PGN games into training examples and write them to disk in chunks.

        Chunks are written when they reach or exceed MAX_CHUNK_SIZE.
        The final chunk may contain fewer examples.
        """

        batch = 0
        chunks: TrainingDataset = []

        TENSOR_PATH.mkdir(parents=True, exist_ok=True)

        with PGN_PATH.open("r", encoding="utf-8") as pgn_file:
            while game := chess.pgn.read_game(pgn_file):
                chunks.extend(PGNParser._parse_game(game))

                if len(chunks) >= MAX_CHUNK_SIZE:
                    PGNParser._write_chunk(chunks, batch)
                    chunks.clear()
                    batch += 1

            if chunks:
                PGNParser._write_chunk(chunks, batch)

    @staticmethod
    def _write_chunk(chunk: TrainingDataset, batch: int) -> None:
        """Serialize a training dataset chunk to disk."""

        torch.save(chunk, TENSOR_PATH / f"{batch:016d}.pt")

    @staticmethod
    def _parse_game(game: chess.pgn.Game) -> TrainingDataset:
        """
        Convert a game's mainline moves into training examples.
        
        Each board position is represented by a 12x8x8 tensor,
        with one plane for each piece type and color.
        """

        board = game.board()
        pairs: TrainingDataset = []

        for move in game.mainline_moves():
            tensor = torch.zeros(12, 8, 8)
            move_id = PGNParser._parse_move(move.uci())

            for square, piece in board.piece_map().items():
                x = square % 8
                y = square // 8
                layer = PIECE_LAYER_MAP[piece.symbol()]
                tensor[layer, y, x] = 1

            pairs.append((tensor, move_id))
            board.push(move)

        return pairs

    @staticmethod
    def _parse_move(move: str) -> int:
        """Encode a UCI move into a unique integer."""

        x1, y1 = move[0], move[1]
        xy1 = ((int(y1) - 1) << 3) + (ord(x1) - ord("a"))
        x2, y2 = move[2], move[3]
        xy2 = ((int(y2) - 1) << 3) + (ord(x2) - ord("a"))

        return ((xy2 << 6) + xy1) * 5 + (PIECE_PROMOTION_MAP[move[4]] if len(move) == 5 else 0)
