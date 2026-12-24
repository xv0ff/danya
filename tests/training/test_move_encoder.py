from unittest import TestCase

import chess

from levi_roseman.training.move_encoder import MoveEncoder


class TestMoveEncoder(TestCase):
    def test_round_trip_initial_position(self) -> None:
        """Every legal move in the starting position should encode and decode correctly."""

        board = chess.Board()

        for move in board.legal_moves:
            with self.subTest(move=move):
                action = MoveEncoder.encode(move, board)
                decoded = MoveEncoder.decode(action, board)

                self.assertEqual(decoded, move)

    def test_round_trip_black_turn(self) -> None:
        """Moves should round-trip correctly when Black is to move."""

        board = chess.Board()
        board.push_san("e4")

        for move in board.legal_moves:
            with self.subTest(move=move):
                action = MoveEncoder.encode(move, board)
                decoded = MoveEncoder.decode(action, board)

                self.assertEqual(decoded, move)

    def test_round_trip_castling(self) -> None:
        """Both kingside and queenside castling should round-trip correctly."""

        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")

        castling_moves = [
            move for move in board.legal_moves
            if board.is_castling(move)
        ]

        self.assertEqual(len(castling_moves), 2)

        for move in castling_moves:
            with self.subTest(move=move):
                action = MoveEncoder.encode(move, board)
                decoded = MoveEncoder.decode(action, board)

                self.assertEqual(decoded, move)

    def test_round_trip_en_passant(self) -> None:
        """En passant captures should round-trip correctly."""

        board = chess.Board()
        board.push_san("e4")
        board.push_san("a6")
        board.push_san("e5")
        board.push_san("d5")

        en_passant_moves = [
            move for move in board.legal_moves
            if board.is_en_passant(move)
        ]

        self.assertEqual(len(en_passant_moves), 1)

        move = en_passant_moves[0]
        action = MoveEncoder.encode(move, board)
        decoded = MoveEncoder.decode(action, board)

        self.assertEqual(decoded, move)

    def test_round_trip_white_promotions(self) -> None:
        """All four promotion types should round-trip correctly for White."""

        board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")

        promotion_moves = [
            move for move in board.legal_moves
            if move.promotion is not None
        ]

        self.assertEqual(len(promotion_moves), 4)

        for move in promotion_moves:
            with self.subTest(promotion=move.promotion):
                action = MoveEncoder.encode(move, board)
                decoded = MoveEncoder.decode(action, board)

                self.assertEqual(decoded, move)

    def test_round_trip_black_promotions(self) -> None:
        """All four promotion types should round-trip correctly for Black."""

        board = chess.Board("4k3/8/8/8/8/8/p7/4K3 b - - 0 1")

        promotion_moves = [
            move for move in board.legal_moves
            if move.promotion is not None
        ]

        self.assertEqual(len(promotion_moves), 4)

        for move in promotion_moves:
            with self.subTest(promotion=move.promotion):
                action = MoveEncoder.encode(move, board)
                decoded = MoveEncoder.decode(action, board)

                self.assertEqual(decoded, move)

    def test_action_range(self) -> None:
        """Every encoded action should be within the 8x8x73 action space."""

        board = chess.Board()

        for move in board.legal_moves:
            action = MoveEncoder.encode(move, board)

            self.assertGreaterEqual(action, 0)
            self.assertLess(action, 4672)

    def test_unique_actions(self) -> None:
        """Different legal moves in the same position should have different actions."""

        board = chess.Board()

        actions = [
            MoveEncoder.encode(move, board)
            for move in board.legal_moves
        ]

        self.assertEqual(len(actions), len(set(actions)))
