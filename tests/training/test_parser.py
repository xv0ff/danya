from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import chess.pgn
import torch

from levi_roseman.training import parser
from levi_roseman.training.parser import PGNParser


class TestPGNParser(TestCase):
    def test_parse_move(self) -> None:
        """Test encoding ordinary UCI moves."""

        self.assertEqual(PGNParser._parse_move("e2e4"), ((28 << 6) + 12) * 5)
        self.assertEqual(PGNParser._parse_move("a1h8"), ((63 << 6) + 0) * 5)
        self.assertEqual(PGNParser._parse_move("h7h8"), ((63 << 6) + 55) * 5)

    def test_parse_move_promotions(self) -> None:
        """Test encoding UCI moves with promotions."""

        base = ((56 << 6) + 48) * 5

        self.assertEqual(PGNParser._parse_move("a7a8n"), base + 1)
        self.assertEqual(PGNParser._parse_move("a7a8b"), base + 2)
        self.assertEqual(PGNParser._parse_move("a7a8r"), base + 3)
        self.assertEqual(PGNParser._parse_move("a7a8q"), base + 4)

    def test_parse_game(self) -> None:
        """Test converting a game's mainline moves into training examples."""

        game = chess.pgn.read_game(StringIO("1. e4 e5 *"))
        examples = PGNParser._parse_game(game)

        self.assertEqual(len(examples), 2)

        first_tensor, first_move = examples[0]
        second_tensor, second_move = examples[1]

        self.assertEqual(first_tensor.shape, (12, 8, 8))
        self.assertEqual(second_tensor.shape, (12, 8, 8))

        self.assertEqual(first_move, PGNParser._parse_move("e2e4"))
        self.assertEqual(second_move, PGNParser._parse_move("e7e5"))

        # The first position should contain the initial board.
        self.assertEqual(first_tensor[0, 1, 4].item(), 1)
        self.assertEqual(first_tensor[6, 6, 4].item(), 1)

        # The second position should reflect White's e4 move.
        self.assertEqual(second_tensor[0, 3, 4].item(), 1)
        self.assertEqual(second_tensor[0, 1, 4].item(), 0)

    def test_parse_game_empty(self) -> None:
        """Test parsing a game without moves."""

        game = chess.pgn.read_game(StringIO("*"))

        self.assertEqual(PGNParser._parse_game(game), [])

    def test_write_games_chunks(self) -> None:
        """Test writing parsed games into separate chunks."""

        pgn_data = """[Event "Game 1"]\n\n1. e4 e5 *\n\n[Event "Game 2"]\n\n1. d4 *"""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensor_path = Path(temp_dir) / "tensors"
            pgn_path.write_text(pgn_data, encoding="utf-8")

            with (
                patch.object(parser, "PGN_PATH", pgn_path),
                patch.object(parser, "TENSOR_PATH", tensor_path),
                patch.object(parser, "MAX_CHUNK_SIZE", 2),
            ):
                PGNParser.write_games()

            chunk_paths = sorted(tensor_path.glob("*.pt"))

            self.assertEqual(len(chunk_paths), 2)
            self.assertEqual(chunk_paths[0].name, "0000000000000000.pt")
            self.assertEqual(chunk_paths[1].name, "0000000000000001.pt")

            first_chunk = torch.load(chunk_paths[0], weights_only=False)
            second_chunk = torch.load(chunk_paths[1], weights_only=False)

            self.assertEqual(len(first_chunk), 2)
            self.assertEqual(len(second_chunk), 1)

    def test_write_games_empty(self) -> None:
        """Test writing no chunks when the PGN file contains no games."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensor_path = Path(temp_dir) / "tensors"
            pgn_path.write_text("", encoding="utf-8")

            with (
                patch.object(parser, "PGN_PATH", pgn_path),
                patch.object(parser, "TENSOR_PATH", tensor_path),
            ):
                PGNParser.write_games()

            self.assertTrue(tensor_path.is_dir())
            self.assertEqual(list(tensor_path.glob("*.pt")), [])
