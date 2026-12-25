import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import chess
import chess.pgn
import torch

from levi_roseman.training import builder
from levi_roseman.training.builder import LDatasetBuilder
from levi_roseman.training.move_encoder import MoveEncoder

TEST_PGN_DATA = """\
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
    def test_parse_game(self) -> None:
        """Test converting a game's mainline moves into training examples."""

        pgn = '[White "gothamchess"]\n[Black "opponent"]\n\n1. e4 e5 2. d4 d5 *'
        game = chess.pgn.read_game(StringIO(pgn))
        examples = LDatasetBuilder._parse_game(game)

        self.assertEqual(len(examples), 2)

        first_tensor, first_move, first_clock = examples[0]
        second_tensor, second_move, second_clock = examples[1]

        self.assertEqual(first_tensor.shape, (18, 8, 8))
        self.assertEqual(second_tensor.shape, (18, 8, 8))
        self.assertEqual(first_tensor.dtype, torch.float32)
        self.assertEqual(second_tensor.dtype, torch.float32)

        first_board = chess.Board()
        first_expected = MoveEncoder.encode(chess.Move.from_uci("e2e4"), first_board)

        second_board = chess.Board()
        second_board.push_uci("e2e4")
        second_board.push_uci("e7e5")
        second_expected = MoveEncoder.encode(chess.Move.from_uci("d2d4"), second_board)

        self.assertEqual(first_move, first_expected)
        self.assertEqual(second_move, second_expected)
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
        examples = LDatasetBuilder._parse_game(game)

        self.assertEqual(examples[0][2], 0.0)
        self.assertEqual(examples[1][2], 0.02)
        self.assertEqual(examples[2][2], 0.04)

    def test_parse_game_black_player(self) -> None:
        """Test extracting examples when GothamChess plays Black."""

        pgn = '[White "opponent"]\n[Black "gothamchess"]\n\n1. e4 e5 2. d4 *'
        game = chess.pgn.read_game(StringIO(pgn))
        examples = LDatasetBuilder._parse_game(game)

        self.assertEqual(len(examples), 1)

        board = chess.Board()
        board.push_uci("e2e4")
        expected = MoveEncoder.encode(chess.Move.from_uci("e7e5"), board)

        self.assertEqual(examples[0][1], expected)

    def test_parse_game_empty(self) -> None:
        """Test parsing a game without moves."""

        pgn = '[White "gothamchess"]\n[Black "opponent"]\n\n*'
        game = chess.pgn.read_game(StringIO(pgn))

        self.assertEqual(LDatasetBuilder._parse_game(game), [])

    def test_write_games_chunks(self) -> None:
        """Test writing parsed games into separate chunks."""

        games = []
        pgn_file = StringIO(TEST_PGN_DATA)

        while game := chess.pgn.read_game(pgn_file):
            games.append(game)

        with TemporaryDirectory() as temp_dir:
            tensor_path = Path(temp_dir)

            with (
                patch.object(builder, "TENSOR_PATH", tensor_path),
                patch.object(builder, "MAX_CHUNK_SIZE", 2),
            ):
                LDatasetBuilder("training").write_games(games)

            chunk_paths = sorted(tensor_path.glob("*.pt"))

            self.assertEqual(len(chunk_paths), 2)
            self.assertEqual(chunk_paths[0].name, "training-0000000000000000.pt")
            self.assertEqual(chunk_paths[1].name, "training-0000000000000001.pt")

            first_chunk = torch.load(chunk_paths[0], weights_only=False)
            second_chunk = torch.load(chunk_paths[1], weights_only=False)

            self.assertEqual(len(first_chunk), 2)
            self.assertEqual(len(second_chunk), 1)

            with (tensor_path / "metadata.json").open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            self.assertEqual(metadata["training"]["total_examples"], 3)
            self.assertEqual(len(metadata["training"]["chunks"]), 2)
            self.assertEqual(metadata["training"]["chunks"][0]["examples"], 2)
            self.assertEqual(metadata["training"]["chunks"][1]["examples"], 1)

    def test_write_games_empty(self) -> None:
        """Test writing metadata without creating chunks when no games are provided."""

        with TemporaryDirectory() as temp_dir:
            tensor_path = Path(temp_dir)

            with patch.object(builder, "TENSOR_PATH", tensor_path):
                LDatasetBuilder("training").write_games([])

            self.assertTrue(tensor_path.is_dir())
            self.assertEqual(list(tensor_path.glob("*.pt")), [])

            with (tensor_path / "metadata.json").open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            self.assertEqual(metadata["training"]["total_examples"], 0)
            self.assertEqual(metadata["training"]["chunks"], [])

    def test_build_splits_games(self) -> None:
        """Test splitting PGN games into training and validation datasets."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensor_path = Path(temp_dir) / "tensors"
            pgn_path.write_text(TEST_PGN_DATA, encoding="utf-8")

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "TENSOR_PATH", tensor_path),
            ):
                LDatasetBuilder.build(validation_ratio=0.5)

            training_files = sorted(tensor_path.glob("training-*.pt"))
            validation_files = sorted(tensor_path.glob("validation-*.pt"))

            self.assertEqual(len(training_files), 1)
            self.assertEqual(len(validation_files), 1)

            training = torch.load(training_files[0], weights_only=False)
            validation = torch.load(validation_files[0], weights_only=False)

            self.assertEqual(len(training) + len(validation), 3)

            with (tensor_path / "metadata.json").open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            self.assertEqual(metadata["training"]["total_examples"], len(training))
            self.assertEqual(metadata["validation"]["total_examples"], len(validation))

    def test_build_reproducible_split(self) -> None:
        """Test that the same seed produces the same game split."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensor_path = Path(temp_dir) / "tensors"
            pgn_path.write_text(TEST_PGN_DATA, encoding="utf-8")

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "TENSOR_PATH", tensor_path),
            ):
                LDatasetBuilder.build(validation_ratio=0.5, seed=42)

                first_training = torch.load(min(tensor_path.glob("training-*.pt")), weights_only=False)
                first_validation = torch.load(min(tensor_path.glob("validation-*.pt")), weights_only=False)

                for path in tensor_path.glob("*.pt"):
                    path.unlink()

                LDatasetBuilder.build(validation_ratio=0.5, seed=42)

                second_training = torch.load(min(tensor_path.glob("training-*.pt")), weights_only=False)
                second_validation = torch.load(min(tensor_path.glob("validation-*.pt")), weights_only=False)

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
                LDatasetBuilder.build()

            self.assertTrue(tensor_path.is_dir())
            self.assertEqual(list(tensor_path.glob("*.pt")), [])

            with (tensor_path / "metadata.json").open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            self.assertEqual(metadata["training"]["total_examples"], 0)
            self.assertEqual(metadata["validation"]["total_examples"], 0)

    def test_build_invalid_validation_ratio(self) -> None:
        """Test rejecting invalid validation ratios."""

        for ratio in (0, 1, -0.1, 1.1):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    LDatasetBuilder.build(validation_ratio=ratio)
    
    def test_build_empty(self) -> None:
        """Test rejecting an empty PGN file."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            pgn_path.write_text("", encoding="utf-8")

            with patch.object(builder, "PGN_PATH", pgn_path):
                with self.assertRaises(ValueError):
                    LDatasetBuilder.build()
