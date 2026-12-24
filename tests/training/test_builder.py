from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import chess
import chess.pgn
import torch

from levi_roseman.training import builder
from levi_roseman.training.builder import DatasetBuilder

PGN_DATA = """\
[Event "Game 1"]
[White "gothamchess"]
[Black "opponent"]

1. e4 e5 2. d4 *

[Event "Game 2"]
[White "gothamchess"]
[Black "opponent"]

1. d4 *
"""


class TestDatasetBuilder(TestCase):
    def test_parse_move(self) -> None:
        """Test encoding ordinary UCI moves."""

        self.assertEqual(DatasetBuilder._parse_move("e2e4"), ((28 << 6) + 12) * 5)
        self.assertEqual(DatasetBuilder._parse_move("a1h8"), ((63 << 6) + 0) * 5)
        self.assertEqual(DatasetBuilder._parse_move("h7h8"), ((63 << 6) + 55) * 5)

    def test_parse_move_promotions(self) -> None:
        """Test encoding UCI moves with promotions."""

        base = ((56 << 6) + 48) * 5

        self.assertEqual(DatasetBuilder._parse_move("a7a8n"), base + 1)
        self.assertEqual(DatasetBuilder._parse_move("a7a8b"), base + 2)
        self.assertEqual(DatasetBuilder._parse_move("a7a8r"), base + 3)
        self.assertEqual(DatasetBuilder._parse_move("a7a8q"), base + 4)

    def test_parse_game(self) -> None:
        """Test converting a game's mainline moves into training examples."""

        pgn = '[White "gothamchess"]\n[Black "opponent"]\n\n1. e4 e5 2. d4 d5 *'
        game = chess.pgn.read_game(StringIO(pgn))
        examples = DatasetBuilder._parse_game(game)

        self.assertEqual(len(examples), 2)

        first_tensor, first_move, first_clock = examples[0]
        second_tensor, second_move, second_clock = examples[1]

        self.assertEqual(first_tensor.shape, (18, 8, 8))
        self.assertEqual(second_tensor.shape, (18, 8, 8))
        self.assertEqual(first_tensor.dtype, torch.float32)
        self.assertEqual(second_tensor.dtype, torch.float32)

        self.assertEqual(first_move, DatasetBuilder._parse_move("e2e4"))
        self.assertEqual(second_move, DatasetBuilder._parse_move("d2d4"))
        self.assertEqual(first_clock, 0.0)
        self.assertEqual(second_clock, 0.0)

        # Initial board piece placement.
        self.assertEqual(first_tensor[0, 6, 4].item(), 1)
        self.assertEqual(first_tensor[6, 1, 4].item(), 1)

        # Side to move and castling rights.
        self.assertTrue(torch.all(first_tensor[12] == 1))
        self.assertTrue(torch.all(first_tensor[13] == 1))
        self.assertTrue(torch.all(first_tensor[14] == 1))
        self.assertTrue(torch.all(first_tensor[15] == 1))
        self.assertTrue(torch.all(first_tensor[16] == 1))

        # Position after 1. e4 e5.
        self.assertEqual(second_tensor[0, 4, 4].item(), 1)
        self.assertEqual(second_tensor[6, 3, 4].item(), 1)
        self.assertEqual(second_tensor[0, 6, 4].item(), 0)

        # En passant target square is e6.
        self.assertEqual(second_tensor[17, 2, 4].item(), 1)

    def test_parse_game_halfmove_clock(self) -> None:
        """Test normalizing the halfmove clock."""

        pgn = '[White "gothamchess"]\n[Black "opponent"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 3. e4 *'
        game = chess.pgn.read_game(StringIO(pgn))
        examples = DatasetBuilder._parse_game(game)

        self.assertEqual(examples[0][2], 0.0)
        self.assertEqual(examples[1][2], 0.02)
        self.assertEqual(examples[2][2], 0.04)

    def test_parse_game_black_player(self) -> None:
        """Test extracting examples when GothamChess plays Black."""

        pgn = '[White "opponent"]\n[Black "gothamchess"]\n\n1. e4 e5 2. d4 *'
        game = chess.pgn.read_game(StringIO(pgn))
        examples = DatasetBuilder._parse_game(game)

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0][1], DatasetBuilder._parse_move("e7e5"))

    def test_parse_game_empty(self) -> None:
        """Test parsing a game without moves."""

        pgn = '[White "gothamchess"]\n[Black "opponent"]\n\n*'
        game = chess.pgn.read_game(StringIO(pgn))

        self.assertEqual(DatasetBuilder._parse_game(game), [])

    def test_write_games_chunks(self) -> None:
        """Test writing parsed games into separate chunks."""

        games = []
        pgn_file = StringIO(PGN_DATA)

        while game := chess.pgn.read_game(pgn_file):
            games.append(game)

        with TemporaryDirectory() as temp_dir:
            tensor_path = Path(temp_dir)

            with (
                patch.object(builder, "TENSOR_PATH", tensor_path),
                patch.object(builder, "MAX_CHUNK_SIZE", 2),
            ):
                DatasetBuilder._write_games(games, "training")

            chunk_paths = sorted(tensor_path.glob("*.pt"))

            self.assertEqual(len(chunk_paths), 2)
            self.assertEqual(chunk_paths[0].name, "training-0000000000000000.pt")
            self.assertEqual(chunk_paths[1].name, "training-0000000000000001.pt")

            first_chunk = torch.load(chunk_paths[0], weights_only=False)
            second_chunk = torch.load(chunk_paths[1], weights_only=False)

            self.assertEqual(len(first_chunk), 2)
            self.assertEqual(len(second_chunk), 1)

    def test_write_games_empty(self) -> None:
        """Test writing no chunks when the game list is empty."""

        with TemporaryDirectory() as temp_dir:
            tensor_path = Path(temp_dir)

            with patch.object(builder, "TENSOR_PATH", tensor_path):
                DatasetBuilder._write_games([], "training")

            self.assertTrue(tensor_path.is_dir())
            self.assertEqual(list(tensor_path.glob("*.pt")), [])

    def test_build_splits_games(self) -> None:
        """Test splitting PGN games into training and validation datasets."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensor_path = Path(temp_dir) / "tensors"
            pgn_path.write_text(PGN_DATA, encoding="utf-8")

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "TENSOR_PATH", tensor_path),
            ):
                DatasetBuilder.build(validation_ratio=0.5)

            training_files = sorted(tensor_path.glob("training-*.pt"))
            validation_files = sorted(tensor_path.glob("validation-*.pt"))

            self.assertEqual(len(training_files), 1)
            self.assertEqual(len(validation_files), 1)

            training = torch.load(training_files[0], weights_only=False)
            validation = torch.load(validation_files[0], weights_only=False)

            self.assertEqual(len(training) + len(validation), 3)

    def test_build_reproducible_split(self) -> None:
        """Test that the same seed produces the same game split."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensor_path = Path(temp_dir) / "tensors"
            pgn_path.write_text(PGN_DATA, encoding="utf-8")

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "TENSOR_PATH", tensor_path),
            ):
                DatasetBuilder.build(validation_ratio=0.5, seed=42)

                first_training = torch.load(sorted(tensor_path.glob("training-*.pt"))[0], weights_only=False)
                first_validation = torch.load(sorted(tensor_path.glob("validation-*.pt"))[0], weights_only=False)

                for path in tensor_path.glob("*.pt"):
                    path.unlink()

                DatasetBuilder.build(validation_ratio=0.5, seed=42)

                second_training = torch.load(sorted(tensor_path.glob("training-*.pt"))[0], weights_only=False)
                second_validation = torch.load(sorted(tensor_path.glob("validation-*.pt"))[0], weights_only=False)

            self.assertEqual([example[1] for example in first_training], [example[1] for example in second_training])
            self.assertEqual([example[1] for example in first_validation], [example[1] for example in second_validation])

    def test_build_empty(self) -> None:
        """Test building datasets from an empty PGN file."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensor_path = Path(temp_dir) / "tensors"
            pgn_path.write_text("", encoding="utf-8")

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "TENSOR_PATH", tensor_path),
            ):
                DatasetBuilder.build()

            self.assertTrue(tensor_path.is_dir())
            self.assertEqual(list(tensor_path.glob("*.pt")), [])
