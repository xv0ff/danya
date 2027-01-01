from datetime import UTC, datetime
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx

from danya.config import CHESSCOM_BASE_URL
from danya.ingestion.fetcher import LGameFetcher

PROFILE_URL = urlsplit(CHESSCOM_BASE_URL).path
GAMES_URL = PROFILE_URL + "/games"

MOCK_DATA_200 = {
    "games": [
        {"pgn": "standard-1", "rules": "chess"},
        {"pgn": "bughouse-1", "rules": "bughouse"},
        {"pgn": "standard-2", "rules": "chess"},
        {"pgn": "chess960-1", "rules": "chess960"},
    ]
}


class TestGameFetcher(TestCase):
    @staticmethod
    def _fetch(handler, current_date=datetime(2026, 12, 1, tzinfo=UTC)):
        """Run fetch_games with a mocked HTTP transport and fixed date."""

        transport = httpx.MockTransport(handler)

        with (
            patch("danya.ingestion.fetcher.datetime", wraps=datetime) as mock_datetime,
            httpx.Client(transport=transport) as client,
            LGameFetcher(client=client) as fetcher,
        ):
            mock_datetime.now.return_value = current_date
            return list(fetcher.fetch_games())

    @staticmethod
    def _handler(joined_date, game_data=MOCK_DATA_200):
        """Create a handler returning mocked profile and monthly responses."""

        timestamp = joined_date.timestamp()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == PROFILE_URL:
                return httpx.Response(200, json={"joined": timestamp})

            return httpx.Response(200, json=game_data)

        return handler

    def test_init(self) -> None:
        """Test default HTTP client configuration."""

        with LGameFetcher() as fetcher:
            user_agent = fetcher._client.headers["User-Agent"]
            self.assertRegex(user_agent, r"^[A-Za-z0-9]{16}$")
            self.assertTrue(fetcher._client.follow_redirects)
            self.assertEqual(fetcher._client.timeout.read, 10.0)

    def test_fetch_games_200(self) -> None:
        """Test fetching standard chess games across multiple months."""

        handler = self._handler(datetime(2025, 1, 1, tzinfo=UTC))
        games = self._fetch(handler)

        self.assertEqual(games, ["standard-1", "standard-2"] * 24)

    def test_fetch_games_filters_variants(self) -> None:
        """Test that only standard chess games are yielded."""

        handler = self._handler(datetime(2026, 12, 1, tzinfo=UTC))
        games = self._fetch(handler)

        self.assertEqual(games, ["standard-1", "standard-2"])

    def test_fetch_games_empty(self) -> None:
        """Test fetching when the player has no games."""

        handler = self._handler(
            datetime(2026, 11, 1, tzinfo=UTC),
            {"games": []},
        )
        games = self._fetch(handler)

        self.assertEqual(games, [])

    def test_fetch_games_single_month(self) -> None:
        """Test fetching games when the player joined this month."""

        handler = self._handler(datetime(2026, 12, 15, tzinfo=UTC))
        games = self._fetch(handler)

        self.assertEqual(games, ["standard-1", "standard-2"])

    def test_fetch_games_year_transition(self) -> None:
        """Test fetching across a December-to-January transition."""

        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request.url.path)

            if request.url.path == PROFILE_URL:
                timestamp = datetime(2025, 12, 1, tzinfo=UTC).timestamp()
                return httpx.Response(200, json={"joined": timestamp})

            return httpx.Response(200, json=MOCK_DATA_200)

        games = self._fetch(handler, datetime(2026, 2, 1, tzinfo=UTC))

        self.assertEqual(len(games), 6)
        self.assertEqual(
            requests[1:],
            [
                f"{GAMES_URL}/2025/12",
                f"{GAMES_URL}/2026/01",
                f"{GAMES_URL}/2026/02",
            ],
        )

    def test_fetch_games_profile_404(self) -> None:
        """Test behavior when the player profile does not exist."""

        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(404)

        with self.assertRaises(httpx.HTTPStatusError):
            self._fetch(handler)

    def test_fetch_games_monthly_500(self) -> None:
        """Test behavior when a monthly game request fails."""

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == PROFILE_URL:
                timestamp = datetime(2026, 11, 1, tzinfo=UTC).timestamp()
                return httpx.Response(200, json={"joined": timestamp})

            return httpx.Response(500)

        with self.assertRaises(httpx.HTTPStatusError):
            self._fetch(handler)

    def test_fetch_games_timeout(self) -> None:
        """Test behavior when an HTTP request times out."""

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Request timed out", request=request)

        with self.assertRaises(httpx.ReadTimeout):
            self._fetch(handler)

    def test_fetch_games_missing_joined(self) -> None:
        """Test behavior when the profile response lacks joined."""

        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={})

        with self.assertRaises(KeyError):
            self._fetch(handler)

    def test_fetch_games_missing_games(self) -> None:
        """Test behavior when the monthly response lacks games."""

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == PROFILE_URL:
                timestamp = datetime(2026, 11, 1, tzinfo=UTC).timestamp()
                return httpx.Response(200, json={"joined": timestamp})

            return httpx.Response(200, json={})

        with self.assertRaises(KeyError):
            self._fetch(handler)

    def test_fetch_games_request_count(self) -> None:
        """Test that one profile and 24 monthly requests are made."""

        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request.url.path)

            if request.url.path == PROFILE_URL:
                timestamp = datetime(2025, 1, 1, tzinfo=UTC).timestamp()
                return httpx.Response(200, json={"joined": timestamp})

            return httpx.Response(200, json=MOCK_DATA_200)

        self._fetch(handler)

        self.assertEqual(len(requests), 25)
        self.assertEqual(requests[0], PROFILE_URL)

    def test_fetch_games_request_paths(self) -> None:
        """Test that monthly requests use the correct year and month."""

        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request.url.path)

            if request.url.path == PROFILE_URL:
                timestamp = datetime(2026, 10, 1, tzinfo=UTC).timestamp()
                return httpx.Response(200, json={"joined": timestamp})

            return httpx.Response(200, json=MOCK_DATA_200)

        self._fetch(handler)

        self.assertEqual(
            requests[1:],
            [
                f"{GAMES_URL}/2026/10",
                f"{GAMES_URL}/2026/11",
                f"{GAMES_URL}/2026/12",
            ],
        )
