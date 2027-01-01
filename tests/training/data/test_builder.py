import json
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self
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


class _InlineProcessPool:
    """Run worker jobs inline so builder tests do not spawn processes."""

    def __init__(self, max_workers: int) -> None:
        self.max_workers = max_workers

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        return None

    @staticmethod
    def map(function, jobs):
        return map(function, jobs)


class TestDatasetBuilder(TestCase):
    """Tests for dataset output, shard processing, and validation."""

    def test_build_shard_can_run_in_a_process(self) -> None:
        with TemporaryDirectory() as directory:
            pgn_path = Path(directory) / "empty.pgn"
            pgn_path.write_text("", encoding="utf-8")
            job = builder.LBuildJob(
                shard_id=0,
                pgn_path=pgn_path,
                is_training_by_game=(),
            )

            with ProcessPoolExecutor(max_workers=1) as pool:
                result = pool.submit(LDatasetBuilder._build_shard, job).result()

        self.assertEqual(
            result,
            {
                "training": {"total_examples": 0, "chunks": []},
                "validation": {"total_examples": 0, "chunks": []},
            },
        )

    @staticmethod
    def _read_games(pgn_text: str) -> list[chess.pgn.Game]:
        games = []
        pgn_file = StringIO(pgn_text)
        while game := chess.pgn.read_game(pgn_file):
            games.append(game)
        return games

    def _write_shards(self, pgns_path: Path) -> tuple[Path, int]:
        games = self._read_games(PGN_DATA)
        pgns_path.mkdir(parents=True)

        shards = []
        for index, game in enumerate(games):
            filename = f"games-{index:016d}.pgn"
            (pgns_path / filename).write_text(f"{game}\n\n", encoding="utf-8")
            shards.append(
                {
                    "file": filename,
                    "start_index": index,
                    "game_count": 1,
                }
            )

        metadata_path = pgns_path / "raw-metadata.json"
        metadata_path.write_text(
            json.dumps({"total_games": len(games), "shards": shards}),
            encoding="utf-8",
        )
        return metadata_path, len(games)

    def test_build_splits_reproducibly_across_shards(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pgns_path = root / "pgns"
            raw_metadata_path, game_count = self._write_shards(pgns_path)
            tensors_path = root / "tensors"
            tensors_metadata_path = tensors_path / "metadata.json"

            with (
                patch.object(builder, "PGNS_PATH", pgns_path),
                patch.object(builder, "PGNS_METADATA_PATH", raw_metadata_path),
                patch.object(builder, "TENSORS_PATH", tensors_path),
                patch.object(builder, "TENSORS_METADATA_PATH", tensors_metadata_path),
                patch.object(builder, "MAX_CHUNK_SIZE", 4),
                patch.object(builder, "NUM_WORKERS", 2),
                patch.object(builder, "ProcessPoolExecutor", _InlineProcessPool),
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

            self.assertEqual(len(self._read_games(PGN_DATA)), game_count)
            self.assertEqual(first_pass.keys(), second_pass.keys())

            for filename, first_chunk in first_pass.items():
                second_chunk = second_pass[filename]
                self.assertEqual(first_chunk.keys(), second_chunk.keys())
                self.assertEqual(set(first_chunk), set(builder.BUFFER_SPECS))

                for name, first_tensor in first_chunk.items():
                    with self.subTest(filename=filename, target=name):
                        torch.testing.assert_close(first_tensor, second_chunk[name])

            metadata = json.loads(tensors_metadata_path.read_text(encoding="utf-8"))
            split_example_counts = sorted(
                (
                    metadata["training"]["total_examples"],
                    metadata["validation"]["total_examples"],
                )
            )
            self.assertEqual(split_example_counts, [1, 2])

            with (
                patch.object(dataset_module, "TENSORS_PATH", tensors_path),
                patch.object(
                    dataset_module, "TENSORS_METADATA_PATH", tensors_metadata_path
                ),
            ):
                board, targets = LDataset("training")[0]

            self.assertEqual(board.shape, (67, 8, 8))
            self.assertEqual(set(targets), set(builder.BUFFER_SPECS) - {"boards"})

    def test_build_requires_two_games(self) -> None:
        with TemporaryDirectory() as directory:
            metadata_path = Path(directory) / "metadata.json"
            metadata_path.write_text(
                json.dumps({"total_games": 1, "shards": []}),
                encoding="utf-8",
            )

            with (
                patch.object(builder, "PGNS_METADATA_PATH", metadata_path),
                self.assertRaisesRegex(ValueError, "at least 2 games"),
            ):
                LDatasetBuilder.build()

    def test_build_rejects_invalid_validation_ratios(self) -> None:
        for ratio in (0, 1, -0.1, 1.1):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                LDatasetBuilder.build(validation_ratio=ratio)
