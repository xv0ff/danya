import secrets
import string
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Self

from httpx import Client

from danya.config import CHESSCOM_API_BASE_URL


class LGameFetcher:
    """Fetch Danya's chess games from the Chess.com Public API."""

    def __init__(self, client: Client | None = None) -> None:
        """
        Initialize the game fetcher.

        Args:
            client: Optional HTTP client for API requests. If omitted, a client
                is created with the default request configuration.
        """

        self._client = client or Client(
            headers=self._generate_headers(),
            follow_redirects=True,
            timeout=10.0
        )

    def fetch_games(self) -> Iterator[str]:
        """
        Fetch and yield Danya's games as PGN strings, starting from their
        Chess.com account creation month and continuing through the current month.

        Yields:
            PGN strings, one for each game returned by the API.
        """

        now = datetime.now(UTC)
        start_year, start_month = self._fetch_join_date()
        end_year, end_month = now.year, now.month

        while (start_year, start_month) <= (end_year, end_month):
            res = self._client.get(f"{CHESSCOM_API_BASE_URL}/games/{start_year}/{start_month:02d}")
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
        """

        res = self._client.get(CHESSCOM_API_BASE_URL)
        res.raise_for_status()
        join_date = datetime.fromtimestamp(res.json()["joined"], tz=UTC)
        return (join_date.year, join_date.month)

    @staticmethod
    def _generate_headers() -> dict[str, str]:
        """
        Generate HTTP headers with a random 16-character alphanumeric user-agent.

        Returns:
            A dictionary containing the User-Agent header.
        """

        return {"User-Agent": "".join(
            secrets.choice(string.ascii_letters + string.digits)
            for _ in range(16)
        )}

    def __enter__(self) -> Self:
        """Return the fetcher when entering a context manager."""

        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        """Close the HTTP client when exiting a context manager."""

        self._client.close()
