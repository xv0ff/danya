from typing import TypedDict

import chess
import numpy as np

from danya.training.data.move_encoder import MoveEncoder

# Maps every piece to its perceieved value.
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# Precomputed masks identifying enemy pawns that would prevent a pawn from being passed.
PASSED_PAWN_MASKS = {
    (color, square): (
        sum(chess.BB_RANKS[r] for r in (
            range(chess.square_rank(square) + 1, 8)
            if color == chess.WHITE else range(chess.square_rank(square))
        ))
        & sum(chess.BB_FILES[f] for f in range(
            max(0, chess.square_file(square) - 1),
            min(8, chess.square_file(square) + 2),
        ))
    )
    for color in chess.COLORS
    for square in chess.SQUARES
}


class LTrainingTargets(TypedDict):
    """Dictionary of policy, value, and auxiliary training targets."""

    policy: int
    value: float
    moved_piece: int
    captured_piece: int
    gives_check: bool
    from_square: int
    to_square: int
    legal_moves: np.ndarray
    attacked_squares: np.ndarray
    defended_squares: np.ndarray
    is_pinned: np.ndarray
    is_passed_pawn: np.ndarray
    material_balance: int


class LBoardAnalyzer:
    """Extract training targets from a chess position."""

    def __init__(self, board: chess.Board) -> None:
        """Initialize the analyzer with the position to evaluate."""

        self._board = board

    def export(self, move: chess.Move, outcome: float) -> LTrainingTargets:
        """
        Extract all training targets for a played move.

        Args:
            move: Move played from the current position.
            outcome: Game result from the modeled player's perspective.

        Returns:
            Dictionary containing policy, value, move, and positional targets.
        """

        normal = self._normalize_move(move)
        policy, targets = self._legal_move_targets(move)
        attacked, defended, pinned = self._piece_control_masks()

        return {
            "policy": policy,
            "value": outcome,
            "moved_piece": self._moved_piece(move),
            "captured_piece": self._captured_piece(move),
            "gives_check": self._gives_check(move),
            "from_square": self._square_cell(normal.from_square),
            "to_square": self._square_cell(normal.to_square),
            "legal_moves": targets,
            "attacked_squares": attacked,
            "defended_squares": defended,
            "is_pinned": pinned,
            "is_passed_pawn": self._passed_pawns(),
            "material_balance": self._material_balance(),
        }

    def _moved_piece(self, move: chess.Move) -> int:
        """
        Return the moved piece's zero-based class index.

        Note: python-chess numbers piece types from 1 to 6, so subtract one to
        match the auxiliary classifier's class indices from 0 to 5.
        """

        piece = self._board.piece_at(move.from_square)
        return piece.piece_type - 1

    def _captured_piece(self, move: chess.Move) -> int:
        """Encode no capture as zero and captured piece color/type as classes 1-12."""

        if not self._board.is_capture(move):
            return 0

        captured_square = (
            move.to_square + (-8 if self._board.turn == chess.WHITE else 8)
            if self._board.is_en_passant(move)
            else move.to_square
        )

        piece = self._board.piece_at(captured_square)
        return piece.piece_type + (6 if piece.color == chess.BLACK else 0)

    def _gives_check(self, move: chess.Move) -> bool:
        """Determine whether playing the move places the opposing king in check."""

        return self._board.gives_check(move)

    def _normalize_move(self, move: chess.Move) -> chess.Move:
        """Rotate a move 180 degrees when Black is to move."""

        if self._board.turn == chess.WHITE:
            return move

        return chess.Move(
            move.from_square ^ 0x3F,
            move.to_square ^ 0x3F,
            move.promotion,
            move.drop
        )

    @staticmethod
    def _square_cell(square: chess.Square) -> int:
        """Convert a chess square to a row-major cell with rank 8 at the top."""

        return (7 - chess.square_rank(square)) * 8 + chess.square_file(square)

    def _legal_move_targets(self, move: chess.Move) -> tuple[int, np.ndarray]:
        """
        Generate the policy index and legal-move target vector.

        Args:
            move: Played move to encode.

        Returns:
            Tuple containing the played move's policy index and a 4672-element
            multi-hot vector marking all legal moves.
        """

        targets = np.zeros(4672, np.uint8)
        policy: int | None = None

        for legal_move in self._board.legal_moves:
            action = MoveEncoder.encode(legal_move, self._board)
            targets[action] = 1

            if legal_move == move:
                policy = action

        if policy is None:
            raise ValueError("Move is not legal in the current position.")

        return policy, targets

    def _piece_control_masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build attacked, defended-piece, and pinned-piece masks.

        Returns:
            A tuple of ``(attacked, defended, pinned)`` masks, each shaped
            ``(2, 8, 8)``. Channel 0 represents White and channel 1 Black.
            Squares are rotated when Black is to move.
        """

        attacked = np.zeros((2, 8, 8), np.uint8)
        defended = np.zeros((2, 8, 8), np.uint8)
        pinned = np.zeros((2, 8, 8), np.uint8)

        for color in chess.COLORS:
            friendly = self._board.occupied_co[color]
            attacks = 0
            pinned_pieces = 0

            for square in chess.SquareSet(friendly):
                attacks |= self._board.attacks_mask(square)

                if self._board.is_pinned(color, square):
                    pinned_pieces |= chess.BB_SQUARES[square]

            self._write_bitboard(attacked, attacks, color)
            self._write_bitboard(defended, attacks & friendly, color)
            self._write_bitboard(pinned, pinned_pieces, color)

        return attacked, defended, pinned

    def _passed_pawns(self) -> np.ndarray:
        """
        Generate masks identifying passed pawns.

        Returns:
            Array shaped (2, 8, 8), with separate channels for White and Black.
        """

        result = np.zeros((2, 8, 8), np.uint8)

        for color in (chess.WHITE, chess.BLACK):
            enemy_pawns = self._board.pieces_mask(chess.PAWN, not color)
            passed_pawns = 0

            for square in self._board.pieces(chess.PAWN, color):
                mask = PASSED_PAWN_MASKS[(color, square)]

                if not enemy_pawns & mask:
                    passed_pawns |= chess.BB_SQUARES[square]

            self._write_bitboard(result, passed_pawns, color)

        return result

    def _material_balance(self) -> int:
        """
        Calculate the material difference between White and Black.

        Uses standard piece values and returns White's material minus
        Black's material.
        """

        balance = 0

        for piece_type, value in PIECE_VALUES.items():
            balance += self._board.pieces_mask(piece_type, chess.WHITE).bit_count() * value
            balance -= self._board.pieces_mask(piece_type, chess.BLACK).bit_count() * value

        return balance

    def _write_bitboard(self, target: np.ndarray, bitboard: int, color: chess.Color) -> None:
        """
        Write a bitboard into a color channel of a spatial target.

        Args:
            target: Destination array shaped (2, 8, 8).
            bitboard: Bitboard containing the squares to mark.
            color: Color whose channel receives the bitboard.
        """

        channel = int(not color)

        bitboard_bytes = bitboard.to_bytes(8, "little")
        bitboard_array = np.frombuffer(bitboard_bytes, np.uint8)
        squares = np.unpackbits(bitboard_array, bitorder="little").reshape(8, 8)

        if self._board.turn == chess.WHITE:
            squares = squares[::-1, :]
        else:
            squares = squares[:, ::-1]

        target[channel] = squares
