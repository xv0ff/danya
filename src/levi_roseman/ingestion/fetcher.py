from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Self

from httpx import Client


class GameFetcher:
    """Fetches Levi's games from the Chess.com Public API."""

    BASE_URL = "https://api.chess.com/pub/player/gothamchess"

    def __init__(self, client: Client | None = None) -> None:
        """Initialize an HTTP client for API requests."""

        self.client = client or Client(
            headers={"User-Agent": "xv0ff/6.7"},
            follow_redirects=True,
            timeout=10.0
        )

    def fetch_games(self) -> Iterator[str]:
        """Yield Levi's games as PGN strings, starting from their join date."""

        now = datetime.now(UTC)
        start_year, start_month = self._fetch_join_date()
        end_year, end_month = now.year, now.month

        while (start_year, start_month) <= (end_year, end_month):
            res = self.client.get(f"{self.BASE_URL}/games/{start_year}/{start_month:02d}")
            res.raise_for_status()

            for game in res.json()["games"]:
                yield game["pgn"]

            start_month += 1

            if start_month > 12:
                start_year += 1
                start_month = 1

    def _fetch_join_date(self) -> tuple[int, int]:
        """Fetch Levi's Chess.com join date as a (year, month) tuple."""

        res = self.client.get(self.BASE_URL)
        res.raise_for_status()
        join_date = datetime.fromtimestamp(res.json()["joined"], tz=UTC)
        return (join_date.year, join_date.month)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.client.close()
