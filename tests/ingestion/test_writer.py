import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from danya.ingestion.writer import write_games

EXPECTED_JSON = {
    "total_games": 3,
    "shards": [
        {
            "file": "games-0000000000000000.pgn",
            "start_index": 0,
            "game_count": 2
        },
        {
            "file": "games-0000000000000001.pgn",
            "start_index": 2,
            "game_count": 1
        }
    ]
}


class TestWriteGames(TestCase):
    """Tests for fetching games into PGN shards."""

    @patch("danya.ingestion.writer.LGameFetcher")
    def test_write_games_splits_shards_and_records_ranges(self, mock_fetcher) -> None:
        games = ["game one", "game two", "game three"]
        fetcher = mock_fetcher.return_value.__enter__.return_value
        fetcher.fetch_games.return_value = iter(games)

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pgns_path = root / "pgns"
            metadata_path = pgns_path / "metadata.json"

            with (
                patch("danya.ingestion.writer.PATH_RAW_PGNS_DIR", pgns_path),
                patch("danya.ingestion.writer.PATH_RAW_PGNS_METADATA_FILE", metadata_path),
                patch("danya.ingestion.writer.DATASET_GAMES_PER_SHARD", 2),
            ):
                write_games()

            shard_paths = sorted(pgns_path.glob("games-*.pgn"))

            self.assertEqual(len(shard_paths), 2)
            self.assertEqual(shard_paths[0].read_text(encoding="utf-8"), "game one\n\ngame two\n\n")
            self.assertEqual(shard_paths[1].read_text(encoding="utf-8"), "game three\n\n")
            self.assertEqual(json.loads(metadata_path.read_text(encoding="utf-8")), EXPECTED_JSON)

        mock_fetcher.assert_called_once_with()
        fetcher.fetch_games.assert_called_once_with()

    @patch("danya.ingestion.writer.LGameFetcher")
    def test_write_games_empty(self, mock_fetcher) -> None:
        """Write an empty shard manifest when no games are returned."""

        fetcher = mock_fetcher.return_value.__enter__.return_value
        fetcher.fetch_games.return_value = iter([])

        with TemporaryDirectory() as temp_dir:
            pgns_path = Path(temp_dir) / "pgns"
            metadata_path = pgns_path / "metadata.json"

            with (
                patch("danya.ingestion.writer.PATH_RAW_PGNS_DIR", pgns_path),
                patch("danya.ingestion.writer.PATH_RAW_PGNS_METADATA_FILE", metadata_path),
            ):
                write_games()

            self.assertEqual(json.loads(metadata_path.read_text(encoding="utf-8")), {"total_games": 0, "shards": []})
            self.assertEqual(list(pgns_path.glob("games-*.pgn")), [])
