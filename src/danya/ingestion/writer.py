import json
from itertools import chain, islice

from danya.config import (
    GAMES_PER_SHARD,
    PGNS_METADATA_PATH,
    PGNS_PATH,
)
from danya.ingestion.fetcher import LGameFetcher


def write_games() -> None:
    """
    Fetch games into PGN shard files and write a shard manifest.

    Each manifest entry records a shard's filename, first global game index,
    and game count. The builder uses these values to preserve the seeded
    train/validation split across shards.
    """

    PGNS_PATH.mkdir(parents=True, exist_ok=True)

    total_games = 0
    shards: list[dict] = []

    with LGameFetcher() as fetcher:
        games = iter(fetcher.fetch_games())

        while True:
            try:
                first_game = next(games)
            except StopIteration:
                break

            shard_id = len(shards)
            shard_name = f"games-{shard_id:016d}.pgn"
            shard_start = total_games
            shard_count = 0

            with (PGNS_PATH / shard_name).open("w", encoding="utf-8") as file:
                shard_games = chain((first_game,), islice(games, GAMES_PER_SHARD - 1))

                for game in shard_games:
                    file.write(f"{game}\n\n")
                    shard_count += 1
                    total_games += 1

            shards.append(
                {
                    "file": shard_name,
                    "start_index": shard_start,
                    "game_count": shard_count,
                }
            )

    PGNS_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PGNS_METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump({"total_games": total_games, "shards": shards}, file)
