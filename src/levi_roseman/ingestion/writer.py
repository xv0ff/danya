from pathlib import Path

from levi_roseman.ingestion.fetcher import LGameFetcher

PGN_PATH = Path("data/raw/levi-roseman.pgn")


def write_games() -> None:
    """
    Fetch Levi's Chess.com games and write them to a PGN file.

    Creates the parent directory if it does not exist. Existing file contents
    are overwritten.

    Returns:
        None. Games are written to PGN_PATH, separated by blank lines.
    """

    PGN_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LGameFetcher() as fetcher, PGN_PATH.open("w", encoding="utf-8") as file:
        for game in fetcher.fetch_games():
            file.write(game)
            file.write("\n\n")
