from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from levi_roseman.ingestion.writer import PGN_PATH, write_games


class TestWriteGames(TestCase):
    @patch("levi_roseman.ingestion.writer.LGameFetcher")
    def test_write_games(self, mock_fetcher) -> None:
        """Test fetching games and writing them to a PGN file."""

        games = ["game one", "game two", "game three"]

        mock_fetcher_instance = mock_fetcher.return_value.__enter__.return_value
        mock_fetcher_instance.fetch_games.return_value = iter(games)

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / PGN_PATH

            with patch("levi_roseman.ingestion.writer.PGN_PATH", path):
                write_games()

            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(encoding="utf-8"), "game one\n\ngame two\n\ngame three\n\n")

        mock_fetcher.assert_called_once_with()
        mock_fetcher_instance = mock_fetcher.return_value.__enter__.return_value
        mock_fetcher_instance.fetch_games.assert_called_once_with()

    @patch("levi_roseman.ingestion.writer.LGameFetcher")
    def test_write_games_empty(self, mock_fetcher) -> None:
        """Test writing an empty PGN file when no games are returned."""

        mock_fetcher_instance = mock_fetcher.return_value.__enter__.return_value
        mock_fetcher_instance.fetch_games.return_value = iter([])

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / PGN_PATH

            with patch("levi_roseman.ingestion.writer.PGN_PATH", path):
                write_games()

            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(encoding="utf-8"), "")
