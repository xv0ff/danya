import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import chess
import chess.pgn
import torch

from danya.training.data import builder
from danya.training.data import dataset as dataset_module
from danya.training.data.builder import LDatasetBuilder
from danya.training.data.dataset import LDataset

PGN_DATA = """\
[Event "White game"]
[White "danielnaroditsky"]
[Black "opponent"]
[Result "1-0"]

1. e4 e5 2. d4 d5 1-0

[Event "Black game"]
[White "opponent"]
[Black "danielnaroditsky"]
[Result "1-0"]

1. e4 e5 2. d4 1-0
"""


class TestDatasetBuilder(TestCase):
    """Tests for dataset output, game splitting, and validation."""

    @staticmethod
    def _read_games(pgn_text: str) -> list[chess.pgn.Game]:
        games = []
        pgn_file = StringIO(pgn_text)
        while game := chess.pgn.read_game(pgn_file):
            games.append(game)
        return games

    def test_build_splits_reproducibly_using_game_metadata(self) -> None:
        game_count = len(self._read_games(PGN_DATA))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            pgn_path = root / "games.pgn"
            raw_metadata_path = root / "raw-metadata.json"
            tensors_path = root / "tensors"

            pgn_path.write_text(PGN_DATA, encoding="utf-8")
            raw_metadata_path.write_text(
                json.dumps({"total_games": game_count}),
                encoding="utf-8",
            )

            with (
                patch.object(builder, "PGN_PATH", pgn_path),
                patch.object(builder, "PGN_METADATA_PATH", raw_metadata_path),
                patch.object(builder, "TENSORS_PATH", tensors_path),
                patch.object(builder, "MAX_CHUNK_SIZE", 4),
            ):
                LDatasetBuilder.build(validation_ratio=0.5, seed=42)
                first_pass = {
                    path.name: torch.load(path, weights_only=True)
                    for path in tensors_path.glob("*.pt")
                }

                LDatasetBuilder.build(validation_ratio=0.5, seed=42)
                second_pass = {
                    path.name: torch.load(path, weights_only=True)
                    for path in tensors_path.glob("*.pt")
                }

            self.assertEqual(first_pass.keys(), second_pass.keys())

            for filename, first_chunk in first_pass.items():
                second_chunk = second_pass[filename]
                self.assertEqual(first_chunk.keys(), second_chunk.keys())
                self.assertEqual(set(first_chunk), set(builder.BUFFER_SPECS))

                for name, first_tensor in first_chunk.items():
                    with self.subTest(filename=filename, target=name):
                        torch.testing.assert_close(first_tensor, second_chunk[name])

            metadata = json.loads(
                (tensors_path / "metadata.json").read_text(encoding="utf-8")
            )
            split_example_counts = sorted((
                metadata["training"]["total_examples"],
                metadata["validation"]["total_examples"],
            ))

            self.assertEqual(split_example_counts, [1, 2])

            with patch.object(dataset_module, "TENSORS_PATH", tensors_path):
                board, targets = LDataset("training")[0]

            self.assertEqual(board.shape, (67, 8, 8))
            self.assertEqual(set(targets), set(builder.BUFFER_SPECS) - {"boards"})

    def test_build_requires_two_games(self) -> None:
        with TemporaryDirectory() as directory:
            metadata_path = Path(directory) / "metadata.json"
            metadata_path.write_text(
                json.dumps({"total_games": 1}),
                encoding="utf-8",
            )

            with (
                patch.object(builder, "PGN_METADATA_PATH", metadata_path),
                self.assertRaisesRegex(ValueError, "at least 2 games"),
            ):
                LDatasetBuilder.build()

    def test_build_rejects_invalid_validation_ratios(self) -> None:
        for ratio in (0, 1, -0.1, 1.1):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                LDatasetBuilder.build(validation_ratio=ratio)
