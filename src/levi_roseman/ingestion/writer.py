import json
from pathlib import Path

from levi_roseman.ingestion.fetcher import LGameFetcher

# Directory containing downloaded PGN data and its metadata.
RAW_PATH = Path("data/raw")

# File where fetched games are stored in PGN format.
PGN_PATH = RAW_PATH / "levi-roseman.pgn"

# File containing metadata about the fetched games.
PGN_METADATA_PATH = RAW_PATH / "metadata.json"


def write_games() -> None:
    """
    Fetch Levi's Chess.com games and write them to a PGN file.

    Creates the parent directory if it does not exist. Existing file contents
    are overwritten. Games are written to PGN_PATH, separated by blank lines.
    """

    PGN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PGN_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_games = 0
    with LGameFetcher() as fetcher, PGN_PATH.open("w", encoding="utf-8") as file:
        for game in fetcher.fetch_games():
            file.write(game)
            file.write("\n\n")
            total_games += 1

    with PGN_METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump({ "total_games": total_games }, file)
