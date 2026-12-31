import unittest
from unittest.mock import patch

import chess
import numpy as np

from danya.training.data.board_analyzer import LBoardAnalyzer
from danya.training.data.move_encoder import MoveEncoder


class TestBoardAnalyzer(unittest.TestCase):
    def test_export_returns_targets_and_complete_legal_move_mask(self) -> None:
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")

        legal_move_count = board.legal_moves.count()

        with patch(
            "danya.training.data.board_analyzer.MoveEncoder.encode",
            wraps=MoveEncoder.encode,
        ) as encode_move:
            targets = LBoardAnalyzer(board).export(move, 0.5)

        self.assertEqual(
            set(targets),
            {
                "policy",
                "value",
                "moved_piece",
                "captured_piece",
                "gives_check",
                "from_square",
                "to_square",
                "legal_moves",
                "attacked_squares",
                "defended_squares",
                "is_pinned",
                "is_passed_pawn",
                "material_balance",
            }
        )

        self.assertEqual(targets["policy"], MoveEncoder.encode(move, board))
        self.assertEqual(targets["value"], 0.5)
        self.assertEqual(targets["moved_piece"], chess.PAWN - 1)
        self.assertEqual(targets["captured_piece"], 0)
        self.assertFalse(targets["gives_check"])
        self.assertEqual(targets["from_square"], 52)
        self.assertEqual(targets["to_square"], 36)
        self.assertEqual(targets["from_square"], targets["policy"] // 73)
        self.assertEqual(targets["legal_moves"].shape, (4672,))
        self.assertEqual(np.count_nonzero(targets["legal_moves"]), legal_move_count)
        self.assertEqual(encode_move.call_count, legal_move_count)

        for name in ("attacked_squares", "defended_squares", "is_pinned", "is_passed_pawn"):
            with self.subTest(target=name):
                self.assertEqual(targets[name].shape, (2, 8, 8))
                self.assertEqual(targets[name].dtype, np.uint8)

        self.assertEqual(targets["material_balance"], 0)

    def test_export_rejects_an_illegal_move(self) -> None:
        board = chess.Board()
        illegal_move = chess.Move.from_uci("e2e5")

        with self.assertRaisesRegex(ValueError, "not legal"):
            LBoardAnalyzer(board).export(illegal_move, 0)

    def test_export_handles_en_passant_capture(self) -> None:
        board = chess.Board()

        for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
            board.push_uci(uci)

        move = chess.Move.from_uci("e5d6")
        targets = LBoardAnalyzer(board).export(move, 1)

        self.assertTrue(board.is_en_passant(move))
        self.assertEqual(targets["captured_piece"], chess.PAWN + 6)

    def test_export_encodes_captured_piece_color(self) -> None:
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("d7d5")
        board.push_uci("h2h3")
        move = chess.Move.from_uci("d5e4")

        targets = LBoardAnalyzer(board).export(move, 0)

        self.assertEqual(targets["captured_piece"], chess.PAWN)

    def test_square_targets_follow_turn_relative_grid(self) -> None:
        board = chess.Board()
        board.push_uci("e2e4")
        move = chess.Move.from_uci("e7e5")

        targets = LBoardAnalyzer(board).export(move, 0)

        self.assertEqual(targets["from_square"], 51)
        self.assertEqual(targets["to_square"], 35)
        self.assertEqual(targets["from_square"], targets["policy"] // 73)

    def test_export_detects_check(self) -> None:
        board = chess.Board("4k3/8/8/8/8/8/R7/7K w - - 0 1")
        move = chess.Move.from_uci("a2a8")
        targets = LBoardAnalyzer(board).export(move, 0)

        self.assertTrue(board.gives_check(move))
        self.assertTrue(targets["gives_check"])

    def test_attacked_and_defended_squares(self) -> None:
        board = chess.Board("4r2k/8/8/8/8/8/4R3/4K3 w - - 0 1")
        targets = LBoardAnalyzer(board).export(chess.Move.from_uci("e2e3"), 0)

        self.assertEqual(targets["is_pinned"][0, 6, 4], 1)
        self.assertEqual(targets["defended_squares"][0, 7, 4], 1)
        self.assertEqual(targets["attacked_squares"][0, 7, 4], 1)
        self.assertEqual(np.count_nonzero(targets["is_pinned"][1]), 0)

    def test_passed_pawn_masks_and_black_perspective(self) -> None:
        white_to_move = chess.Board("7k/8/8/1p6/P7/8/8/4K3 w - - 0 1")
        white_targets = LBoardAnalyzer(white_to_move).export(chess.Move.from_uci("a4a5"), 0)

        self.assertEqual(white_targets["is_passed_pawn"][0, 4, 0], 0)
        self.assertEqual(white_targets["is_passed_pawn"][1, 3, 1], 0)

        white_passed = chess.Board("7k/8/8/8/P7/8/8/4K3 w - - 0 1")
        white_passed_targets = LBoardAnalyzer(white_passed).export(
            chess.Move.from_uci("a4a5"),
            0,
        )
        self.assertEqual(white_passed_targets["is_passed_pawn"][0, 4, 0], 1)

        black_to_move = chess.Board("7k/8/8/1p6/8/8/8/4K3 b - - 0 1")
        black_move = chess.Move.from_uci("b5b4")
        black_targets = LBoardAnalyzer(black_to_move).export(black_move, 0)

        self.assertEqual(black_targets["is_passed_pawn"][1, 4, 6], 1)
        self.assertEqual(black_targets["from_square"], 38)
        self.assertEqual(black_targets["to_square"], 30)

    def test_material_balance(self) -> None:
        board = chess.Board("4k3/8/8/8/8/8/R7/4K3 w - - 0 1")
        targets = LBoardAnalyzer(board).export(chess.Move.from_uci("a2a3"), 0)

        self.assertEqual(targets["material_balance"], 5)
