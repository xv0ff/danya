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

TEST_PGN_DATA_1 = """\
[Event "Game 1"]
[White "gothamchess"]
[Black "opponent"]

1. e4 e5 2. d4 *

[Event "Game 2"]
[White "gothamchess"]
[Black "opponent"]

1. d4 *
"""


TEST_PGN_DATA_2 = """\
[Event "Game 2"]
[White "gothamchess"]
[Black "opponent"]

1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. Nf3 Nf6 6. Ng1 Ng8 \
7. Nf3 Nf6 8. Ng1 Ng8 9. Nf3 Nf6 10. Ng1 Ng8 11. Nf3 Nf6 12. Ng1 Ng8 \
13. Nf3 Nf6 14. Ng1 Ng8 15. Nf3 Nf6 16. Ng1 Ng8 17. Nf3 Nf6 18. Ng1 Ng8 \
19. Nf3 Nf6 20. Ng1 Ng8 21. Nf3 Nf6 22. Ng1 Ng8 23. Nf3 Nf6 24. Ng1 Ng8 \
25. Nf3 Nf6 26. Ng1 Ng8 27. Nf3 Nf6 28. Ng1 Ng8 29. Nf3 Nf6 30. Ng1 Ng8 \
31. Nf3 Nf6 32. Ng1 Ng8 33. Nf3 Nf6 34. Ng1 Ng8 35. Nf3 Nf6 36. Ng1 Ng8 \
37. Nf3 Nf6 38. Ng1 Ng8 39. Nf3 Nf6 40. Ng1 Ng8 41. Nf3 Nf6 42. Ng1 Ng8 \
43. Nf3 Nf6 44. Ng1 Ng8 45. Nf3 Nf6 46. Ng1 Ng8 47. Nf3 Nf6 48. Ng1 Ng8 \
49. Nf3 Nf6 50. Ng1 Ng8 51. Nf3 Nf6 *
"""


class TestDatasetBuilder(TestCase):
    """Tests for building the training and validation datasets."""

    def _parse_examples(self, game: chess.pgn.Game) -> list[tuple[torch.Tensor, int]]:
        """Parse a game and immediately encode each yielded board."""

        examples = []
        builder = LDatasetBuilder("training")

        for board, move_id in LDatasetBuilder._parse_game(game):
            tensor = torch.zeros((67, 8, 8), dtype=torch.float32)
            tensor = builder._encode_board(board, tensor)
            examples.append((tensor, move_id))

        return examples

    def test_parse_game(self) -> None:
        """Test converting a game's mainline moves into training examples."""

        pgn = '[White "gothamchess"]\n[Black "opponent"]\n\n1. e4 e5 2. d4 d5 *'
        game = chess.pgn.read_game(StringIO(pgn))
        examples = self._parse_examples(game)

        self.assertEqual(len(examples), 2)

        first_tensor, first_move = examples[0]
        second_tensor, second_move = examples[1]

        self.assertEqual(first_tensor.shape, (67, 8, 8))
        self.assertEqual(second_tensor.shape, (67, 8, 8))
        self.assertEqual(first_tensor.dtype, torch.float32)
        self.assertEqual(second_tensor.dtype, torch.float32)

        first_board = chess.Board()
        first_expected = MoveEncoder.encode(
            chess.Move.from_uci("e2e4"),
            first_board,
        )

        second_board = chess.Board()
        second_board.push_uci("e2e4")
        second_board.push_uci("e7e5")
        second_expected = MoveEncoder.encode(
            chess.Move.from_uci("d2d4"),
            second_board,
        )

        self.assertEqual(first_move, first_expected)
        self.assertEqual(second_move, second_expected)

        # Initial board piece placement.
        self.assertEqual(first_tensor[0, 6, 4].item(), 1)
        self.assertEqual(first_tensor[6, 1, 4].item(), 1)

        # Side to move and castling rights.
        self.assertTrue(torch.all(first_tensor[60] == 1))
        self.assertTrue(torch.all(first_tensor[61] == 1))
        self.assertTrue(torch.all(first_tensor[62] == 1))
        self.assertTrue(torch.all(first_tensor[63] == 1))
        self.assertTrue(torch.all(first_tensor[64] == 1))

        # Halfmove clock.
        self.assertTrue(torch.all(first_tensor[65] == 0))
        self.assertTrue(torch.all(second_tensor[65] == 0))

        # Position after 1. e4 e5.
        self.assertEqual(second_tensor[0, 4, 4].item(), 1)
        self.assertEqual(second_tensor[6, 3, 4].item(), 1)
        self.assertEqual(second_tensor[0, 6, 4].item(), 0)

        # En passant target square is e6.
        self.assertEqual(second_tensor[66, 2, 4].item(), 1)

    def test_parse_game_halfmove_clock(self) -> None:
        """Test normalizing the halfmove clock."""

        pgn = '[White "gothamchess"]\n[Black "opponent"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 3. e4 *'
        game = chess.pgn.read_game(StringIO(pgn))
        examples = self._parse_examples(game)

        self.assertEqual(len(examples), 3)
        self.assertTrue(torch.all(examples[0][0][65] == 0.0))
        self.assertTrue(torch.all(examples[1][0][65] == 0.02))
        self.assertTrue(torch.all(examples[2][0][65] == 0.04))

    def test_parse_game_halfmove_clock_cap(self) -> None:
        """Test that the halfmove clock is capped at 100."""

        game = chess.pgn.read_game(StringIO(TEST_PGN_DATA_2))
        examples = self._parse_examples(game)

        self.assertTrue(torch.all(examples[-1][0][65] == 1.0))

    def test_parse_game_black_player(self) -> None:
        """Test extracting examples when GothamChess plays Black."""

        pgn = '[White "opponent"]\n[Black "gothamchess"]\n\n1. e4 e5 2. d4 *'
        game = chess.pgn.read_game(StringIO(pgn))
        examples = list(LDatasetBuilder._parse_game(game))

        self.assertEqual(len(examples), 1)

        board = chess.Board()
        board.push_uci("e2e4")
        expected = MoveEncoder.encode(
            chess.Move.from_uci("e7e5"),
            board,
        )

        self.assertEqual(examples[0][1], expected)

    def test_parse_game_missing_player(self) -> None:
        """Test rejecting a game that does not contain GothamChess."""

        pgn = '[White "player1"]\n[Black "player2"]\n\n1. e4 e5 *'
        game = chess.pgn.read_game(StringIO(pgn))

        with self.assertRaises(ValueError):
            list(LDatasetBuilder._parse_game(game))

    def test_parse_game_empty(self) -> None:
        """Test parsing a game without moves."""

        pgn = '[White "gothamchess"]\n[Black "opponent"]\n\n*'
        game = chess.pgn.read_game(StringIO(pgn))

        self.assertEqual(list(LDatasetBuilder._parse_game(game)), [])

    def test_write_games_chunks(self) -> None:
        """Test writing parsed games into separate chunks."""

        games = []
        pgn_file = StringIO(TEST_PGN_DATA_1)

        while game := chess.pgn.read_game(pgn_file):
            games.append(game)

        with TemporaryDirectory() as temp_dir:
            tensors_path = Path(temp_dir)

            with (
                patch.object(builder, "TENSORS_PATH", tensors_path),
                patch.object(builder, "MAX_CHUNK_SIZE", 2),
            ):
                LDatasetBuilder("training").write_games(games)

            chunk_paths = sorted(tensors_path.glob("*.pt"))

            self.assertEqual(len(chunk_paths), 2)
            self.assertEqual(
                chunk_paths[0].name,
                "training-0000000000000000.pt",
            )
            self.assertEqual(
                chunk_paths[1].name,
                "training-0000000000000001.pt",
            )

            first_boards, first_labels = torch.load(
                chunk_paths[0],
                weights_only=True,
            )
            second_boards, second_labels = torch.load(
                chunk_paths[1],
                weights_only=True,
            )

            self.assertEqual(first_boards.shape, (2, 67, 8, 8))
            self.assertEqual(first_labels.shape, (2,))
            self.assertEqual(second_boards.shape, (1, 67, 8, 8))
            self.assertEqual(second_labels.shape, (1,))

            with (tensors_path / "metadata.json").open(
                "r",
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

            self.assertEqual(metadata["training"]["total_examples"], 3)
            self.assertEqual(len(metadata["training"]["chunks"]), 2)
            self.assertEqual(
                metadata["training"]["chunks"][0]["examples"],
                2,
            )
            self.assertEqual(
                metadata["training"]["chunks"][1]["examples"],
                1,
            )

    def test_write_games_empty(self) -> None:
        """Test writing metadata without creating chunks when no games are provided."""

        with TemporaryDirectory() as temp_dir:
            tensors_path = Path(temp_dir)

            with patch.object(builder, "TENSORS_PATH", tensors_path):
                LDatasetBuilder("training").write_games([])

            self.assertTrue(tensors_path.is_dir())
            self.assertEqual(list(tensors_path.glob("*.pt")), [])

            with (tensors_path / "metadata.json").open(
                "r",
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

            self.assertEqual(metadata["training"]["total_examples"], 0)
            self.assertEqual(metadata["training"]["chunks"], [])

    def test_write_games_preserves_other_split_metadata(self) -> None:
        """Test updating one split without overwriting another split's metadata."""

        with TemporaryDirectory() as temp_dir:
            tensors_path = Path(temp_dir)

            existing_metadata = {
                "validation": {
                    "total_examples": 10,
                    "chunks": [
                        {
                            "file": "validation-0000000000000000.pt",
                            "examples": 10,
                        }
                    ],
                }
            }
            (tensors_path / "metadata.json").write_text(
                json.dumps(existing_metadata),
                encoding="utf-8",
            )

            with patch.object(builder, "TENSORS_PATH", tensors_path):
                LDatasetBuilder("training").write_games([])

            with (tensors_path / "metadata.json").open(
                "r",
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

            self.assertEqual(
                metadata["validation"],
                existing_metadata["validation"],
            )
            self.assertEqual(metadata["training"]["total_examples"], 0)

    def test_build_splits_games(self) -> None:
        """Test splitting PGN games into training and validation datasets."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensors_path = Path(temp_dir) / "tensors"
            pgn_path.write_text(TEST_PGN_DATA_1, encoding="utf-8")

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "TENSORS_PATH", tensors_path),
            ):
                LDatasetBuilder.build(validation_ratio=0.5)

            training_files = sorted(tensors_path.glob("training-*.pt"))
            validation_files = sorted(tensors_path.glob("validation-*.pt"))

            self.assertEqual(len(training_files), 1)
            self.assertEqual(len(validation_files), 1)

            training_boards, training_labels = torch.load(
                training_files[0],
                weights_only=True,
            )
            validation_boards, validation_labels = torch.load(
                validation_files[0],
                weights_only=True,
            )

            self.assertEqual(
                training_boards.shape[0] + validation_boards.shape[0],
                3,
            )
            self.assertEqual(
                training_labels.shape[0] + validation_labels.shape[0],
                3,
            )

            with (tensors_path / "metadata.json").open(
                "r",
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

            self.assertEqual(
                metadata["training"]["total_examples"],
                training_labels.shape[0],
            )
            self.assertEqual(
                metadata["validation"]["total_examples"],
                validation_labels.shape[0],
            )

    def test_build_reproducible_split(self) -> None:
        """Test that the same seed produces the same game split."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensors_path = Path(temp_dir) / "tensors"
            pgn_path.write_text(TEST_PGN_DATA_1, encoding="utf-8")

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "TENSORS_PATH", tensors_path),
            ):
                LDatasetBuilder.build(validation_ratio=0.5, seed=42)

                _, first_training_labels = torch.load(
                    min(tensors_path.glob("training-*.pt")),
                    weights_only=True,
                )
                _, first_validation_labels = torch.load(
                    min(tensors_path.glob("validation-*.pt")),
                    weights_only=True,
                )

                for path in tensors_path.glob("*.pt"):
                    path.unlink()

                LDatasetBuilder.build(validation_ratio=0.5, seed=42)

                _, second_training_labels = torch.load(
                    min(tensors_path.glob("training-*.pt")),
                    weights_only=True,
                )
                _, second_validation_labels = torch.load(
                    min(tensors_path.glob("validation-*.pt")),
                    weights_only=True,
                )

            self.assertTrue(
                torch.equal(
                    first_training_labels,
                    second_training_labels,
                )
            )
            self.assertTrue(
                torch.equal(
                    first_validation_labels,
                    second_validation_labels,
                )
            )

    def test_build_empty_pgn(self) -> None:
        """Test rejecting an empty PGN file."""

        with TemporaryDirectory() as temp_dir:
            pgn_path = Path(temp_dir) / "games.pgn"
            tensors_path = Path(temp_dir) / "tensors"
            pgn_path.write_text("", encoding="utf-8")

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "TENSORS_PATH", tensors_path),
                self.assertRaises(ValueError),
            ):
                LDatasetBuilder.build()

    def test_build_invalid_validation_ratio(self) -> None:
        """Test rejecting invalid validation ratios."""

        for ratio in (0, 1, -0.1, 1.1):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                LDatasetBuilder.build(validation_ratio=ratio)
