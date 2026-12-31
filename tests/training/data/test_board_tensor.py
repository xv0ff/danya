import unittest

import chess
import numpy as np

from danya.training.data.board_analyzer import LBoardAnalyzer
from danya.training.data.board_tensor import PIECE_LAYER_MAP, LBoardTensor


class TestBoardTensor(unittest.TestCase):
    """Tests for incremental piece planes and sampled-position history."""

    @staticmethod
    def _reference_planes(board: chess.Board) -> np.ndarray:
        """Build piece planes directly from a board for comparison."""

        planes = np.zeros((12, 8, 8), dtype=np.uint8)

        for square, piece in board.piece_map().items():
            layer = PIECE_LAYER_MAP[(piece.piece_type, piece.color)]
            y, x = 7 - chess.square_rank(square), chess.square_file(square)
            planes[layer, y, x] = 1

        return planes

    @staticmethod
    def _orient_planes(planes: np.ndarray, turn: chess.Color) -> np.ndarray:
        """Apply the expected current-player orientation."""

        return planes[:, ::-1, ::-1] if turn == chess.BLACK else planes

    def _assert_moves_keep_planes_in_sync(self, board: chess.Board, uci_moves: list[str]) -> None:
        """Verify incremental updates match a fresh board encoding after each move."""

        tensor = LBoardTensor()
        tensor.initialize(board)

        np.testing.assert_array_equal(tensor.last_board, self._reference_planes(board))

        for uci in uci_moves:
            move = chess.Move.from_uci(uci)
            self.assertIn(move, board.legal_moves)
            tensor.advance(board, move)
            board.push(move)

            np.testing.assert_array_equal(
                tensor.last_board,
                self._reference_planes(board),
                f"Piece planes differ after {uci}.",
            )

    def test_incremental_updates_handle_special_moves(self) -> None:
        """Keep piece planes correct through castling, en passant, and promotion."""

        self._assert_moves_keep_planes_in_sync(
            chess.Board(),
            [
                "e2e4", "e7e5", "g1f3", "b8c6",
                "f1b5", "a7a6", "b5a4", "g8f6",
                "e1g1",
            ],
        )
        self._assert_moves_keep_planes_in_sync(
            chess.Board(),
            ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6"],
        )
        self._assert_moves_keep_planes_in_sync(
            chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1"),
            ["a7a8n"],
        )

    def test_export_encodes_current_and_previous_positions(self) -> None:
        """Encode the current position and right-aligned prior history."""

        board = chess.Board()
        tensor = LBoardTensor()
        tensor.initialize(board)

        first_sample = np.empty((67, 8, 8), dtype=np.uint8)
        tensor.export(board, first_sample)
        np.testing.assert_array_equal(first_sample[:12], self._reference_planes(board))
        self.assertEqual(np.count_nonzero(first_sample[12:60]), 0)

        first_position = self._reference_planes(board)
        move = chess.Move.from_uci("e2e4")
        tensor.advance(board, move)
        board.push(move)

        second_sample = np.empty((67, 8, 8), dtype=np.uint8)
        tensor.export(board, second_sample)
        np.testing.assert_array_equal(
            second_sample[:12],
            self._orient_planes(self._reference_planes(board), board.turn),
        )
        self.assertEqual(np.count_nonzero(second_sample[12:48]), 0)
        np.testing.assert_array_equal(
            second_sample[48:60],
            self._orient_planes(first_position, board.turn),
        )

    def test_export_rotates_black_position_and_en_passant_square(self) -> None:
        """Rotate Black's spatial inputs and en-passant target together."""

        board = chess.Board()
        board.push_uci("e2e4")
        tensor = LBoardTensor()
        tensor.initialize(board)

        sample = np.empty((67, 8, 8), dtype=np.uint8)
        tensor.export(board, sample)
        targets = LBoardAnalyzer(board).export(chess.Move.from_uci("e7e5"), 0)

        np.testing.assert_array_equal(
            sample[:12],
            self._reference_planes(board)[:, ::-1, ::-1],
        )
        from_row, from_file = divmod(targets["from_square"], 8)
        self.assertEqual(sample[6, from_row, from_file], 1)
        self.assertEqual(sample[66, 2, 3], 1)
        self.assertEqual(sample[60, 0, 0], int(chess.BLACK))

    def test_history_ring_wraps_in_chronological_order(self) -> None:
        """Keep the four most recent historical positions ordered after wraparound."""

        board = chess.Board()
        tensor = LBoardTensor()
        tensor.initialize(board)

        samples = []
        moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]

        for uci in moves:
            sample_turn = board.turn
            sample = np.empty((67, 8, 8), dtype=np.uint8)
            tensor.export(board, sample)
            samples.append(self._reference_planes(board))

            np.testing.assert_array_equal(
                sample[:12],
                self._orient_planes(samples[-1], sample_turn),
            )

            move = chess.Move.from_uci(uci)
            tensor.advance(board, move)
            board.push(move)

        np.testing.assert_array_equal(
            sample[:12],
            self._orient_planes(samples[-1], sample_turn),
        )
        for index, expected_position in enumerate(samples[-5:-1]):
            plane_start = 12 + index * 12
            np.testing.assert_array_equal(
                sample[plane_start : plane_start + 12],
                self._orient_planes(expected_position, sample_turn),
            )

    def test_initialize_resets_history_between_games(self) -> None:
        """Clear history when initializing a new game."""

        board = chess.Board()
        tensor = LBoardTensor()
        tensor.initialize(board)
        sample = np.empty((67, 8, 8), dtype=np.uint8)
        tensor.export(board, sample)
        self.assertEqual(tensor.history_count, 1)

        tensor.initialize(chess.Board())
        self.assertEqual(tensor.history_count, 0)
        self.assertEqual(tensor.history_next, 0)
        self.assertEqual(np.count_nonzero(tensor.history), 0)
