from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Self

from httpx import Client


class LGameFetcher:
    """Fetch Levi's chess games from the Chess.com Public API."""

    BASE_URL = "https://api.chess.com/pub/player/gothamchess"

    def __init__(self, client: Client | None = None) -> None:
        """
        Initialize the game fetcher.

        Args:
            client: Optional HTTP client for API requests. If omitted, a client
                is created with the default request configuration.
        """

        self._client = client or Client(
            headers={"User-Agent": "xv0ff/6.7"},
            follow_redirects=True,
            timeout=10.0
        )

    def fetch_games(self) -> Iterator[str]:
        """
        Fetch and yield Levi's games as PGN strings, starting from their
        Chess.com account creation month and continuing through the current month.

        Yields:
            PGN strings, one for each game returned by the API.

        Raises:
            httpx.HTTPStatusError: If an API request returns an unsuccessful status.
            httpx.RequestError: If an HTTP request fails.
        """

        now = datetime.now(UTC)
        start_year, start_month = self._fetch_join_date()
        end_year, end_month = now.year, now.month

        while (start_year, start_month) <= (end_year, end_month):
            res = self._client.get(f"{self.BASE_URL}/games/{start_year}/{start_month:02d}")
            res.raise_for_status()

            for game in res.json()["games"]:
                if game["rules"] == "chess":
                    yield game["pgn"]

            start_month += 1

            if start_month > 12:
                start_year += 1
                start_month = 1

    def _fetch_join_date(self) -> tuple[int, int]:
        """
        Retrieve the Chess.com account creation date.

        Returns:
            A tuple containing the account creation year and month.

        Raises:
            httpx.HTTPStatusError: If the API request returns an unsuccessful status.
            httpx.RequestError: If the HTTP request fails.
        """

        res = self._client.get(self.BASE_URL)
        res.raise_for_status()
        join_date = datetime.fromtimestamp(res.json()["joined"], tz=UTC)
        return (join_date.year, join_date.month)

    def __enter__(self) -> Self:
        """Return the fetcher when entering a context manager."""

        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Close the HTTP client when exiting a context manager."""

        self._client.close()
