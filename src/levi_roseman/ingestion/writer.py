from pathlib import Path

from levi_roseman.ingestion.fetcher import GameFetcher

OUTPUT_PATH = Path("data/raw/levi-roseman.pgn")


def write_games() -> None:
    """Fetch Levi's Chess.com games and write them to a PGN file."""

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    with GameFetcher() as fetcher:
        with OUTPUT_PATH.open("w", encoding="utf-8") as file:
            for game in fetcher.fetch_games():
                file.write(game)
                file.write("\n\n")
