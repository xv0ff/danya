from itertools import product

import chess
import numpy as np

# Maps each piece type and color to its tensor layer.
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


class LBoardTensor:
    """Maintain piece-placement planes and historical board positions."""

    def __init__(self) -> None:
        """Initialize reusable buffers for board encoding and position history."""

        self.last_board = np.zeros((12, 8, 8), dtype=np.uint8)
        self.history = np.zeros((4, 12, 8, 8), dtype=np.uint8)
        self.history_count = 0
        self.history_next = 0

    def initialize(self, board: chess.Board) -> None:
        """
        Load an initial board position and reset historical positions.

        Args:
            board: Initial chess position to encode.
        """

        self._load_position(board)
        self.history.fill(0)
        self.history_count = 0
        self.history_next = 0

    def advance(self, board: chess.Board, move: chess.Move) -> None:
        """
        Update piece-placement planes after a legal move.

        Args:
            board: Current chess position before the move.
            move: Legal move to apply to the internal piece representation.
        """

        moving_piece = board.piece_at(move.from_square)
        self._clear_square(move.from_square)
        
        # En passant captures the pawn one rank behind the destination square.
        capture_square = (
            move.to_square + (-8 if board.turn == chess.WHITE else 8)
            if board.is_en_passant(move)
            else move.to_square
        )

        moved_piece = chess.Piece(
            move.promotion or moving_piece.piece_type,
            moving_piece.color,
        )
        
        self._clear_square(capture_square)
        self._place_piece(move.to_square, moved_piece)

        if board.is_castling(move):
            rank = chess.square_rank(move.from_square)

            if board.is_kingside_castling(move):
                rook_from = chess.square(7, rank)
                rook_to = chess.square(5, rank)
            else:
                rook_from = chess.square(0, rank)
                rook_to = chess.square(3, rank)

            rook = board.piece_at(rook_from)

            self._clear_square(rook_from)
            self._clear_square(rook_to)
            self._place_piece(rook_to, rook)

    def export(self, board: chess.Board, destination: np.ndarray) -> None:
        """
        Encode the current position and its history into a destination tensor.

        Stores the current piece placement in planes 0-11, up to four previous
        sampled positions in planes 12-59, and board metadata in planes 60-66.
        Spatial planes are rotated 180 degrees when Black is to move.

        Args:
            board: Current chess position whose metadata should be encoded.
            destination: Preallocated NumPy array with shape (67, 8, 8).
        """

        # Keep the input grid aligned with turn-relative move and target labels.
        destination[:12] = self._normalize_planes(self.last_board, board.turn)
        destination[12:60].fill(0)

        history_start = 60 - self.history_count * 12
        history_oldest = self.history_next if self.history_count == len(self.history) else 0

        # Encode previous sampled positions from oldest to newest.
        for offset in range(self.history_count):
            history_index = (history_oldest + offset) % len(self.history)
            plane_start = history_start + offset * 12

            destination[plane_start:plane_start + 12] = self._normalize_planes(
                self.history[history_index],
                board.turn
            )

        # Append the current position and advance the circular buffer index.
        self.history[self.history_next] = self.last_board
        self.history_next = (self.history_next + 1) % len(self.history)
        self.history_count = min(self.history_count + 1, len(self.history))

        # Encode turn, castling rights, and halfmove clock.
        destination[60].fill(int(board.turn))
        destination[61].fill(int(board.has_kingside_castling_rights(chess.WHITE)))
        destination[62].fill(int(board.has_queenside_castling_rights(chess.WHITE)))
        destination[63].fill(int(board.has_kingside_castling_rights(chess.BLACK)))
        destination[64].fill(int(board.has_queenside_castling_rights(chess.BLACK)))
        destination[65].fill(min(board.halfmove_clock, 100))
        destination[66].fill(0)

        # Encode the en passant target square.
        if board.ep_square is not None:
            ep_square = board.ep_square ^ (0 if board.turn == chess.WHITE else 0x3F)
            y, x = self._square_coordinates(ep_square)
            destination[66, y, x] = 1

    def _load_position(self, board: chess.Board) -> None:
        """
        Rebuild piece-placement planes from a complete chess position.

        Args:
            board: Chess position to encode.
        """

        self.last_board.fill(0)

        for piece_type, color in product(chess.PIECE_TYPES, chess.COLORS):
            layer = PIECE_LAYER_MAP[(piece_type, color)]
            mask = board.pieces_mask(piece_type, color)

            while mask:
                bit = mask & -mask
                square = bit.bit_length() - 1
                y, x = self._square_coordinates(square)
                self.last_board[layer, y, x] = 1
                mask ^= bit

    def _clear_square(self, square: chess.Square) -> None:
        """
        Remove any piece occupying a square from all piece planes.

        Args:
            square: Board square to clear.
        """

        y, x = self._square_coordinates(square)
        self.last_board[:, y, x] = 0

    def _place_piece(self, square: chess.Square, piece: chess.Piece) -> None:
        """
        Place a piece on the corresponding piece-placement plane.

        Args:
            square: Board square where the piece should be placed.
            piece: Chess piece to encode.
        """

        layer = PIECE_LAYER_MAP[(piece.piece_type, piece.color)]
        y, x = self._square_coordinates(square)
        self.last_board[layer, y, x] = 1

    @staticmethod
    def _normalize_planes(planes: np.ndarray, turn: chess.Color) -> np.ndarray:
        """
        Orient spatial planes from the perspective of the side to move.

        Args:
            planes: NumPy array of spatial planes with shape (C, 8, 8).
            turn: Color of the side to move.

        Returns:
            Spatial planes in the side-to-move orientation.
        """

        return planes if turn == chess.WHITE else planes[:, ::-1, ::-1]

    @staticmethod
    def _square_coordinates(square: chess.Square) -> tuple[int, int]:
        """
        Convert a chess square into row and column tensor coordinates.
        The returned coordinates use a board orientation where White's
        perspective has rank 8 at the top and rank 1 at the bottom.

        Args:
            square: Chess square to convert.

        Returns:
            Tuple containing the tensor row and column.
        """

        return 7 - chess.square_rank(square), chess.square_file(square)
