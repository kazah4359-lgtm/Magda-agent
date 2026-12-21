"""The Telegram bot must authenticate to the Consciousness API."""
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

from magda_agent import main


def test_api_headers_with_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured MAGDA_API_TOKEN becomes a Bearer Authorization header."""
    monkeypatch.setenv("MAGDA_API_TOKEN", "secret-token")
    assert main._api_headers() == {"Authorization": "Bearer secret-token"}


def test_api_headers_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a token no Authorization header is sent."""
    monkeypatch.delenv("MAGDA_API_TOKEN", raising=False)
    assert main._api_headers() == {}


@pytest.mark.asyncio
@respx.mock
async def test_text_message_sends_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain text message reaches /process with the bearer token."""
    monkeypatch.setenv("MAGDA_API_TOKEN", "secret-token")
    route = respx.post(f"{main.CONSCIOUSNESS_API_URL}/process").mock(
        return_value=httpx.Response(200, json={"response": "hi"})
    )

    message = MagicMock()
    message.text = "hello"
    message.chat.id = 1
    message.from_user.id = 42
    message.bot.send_chat_action = AsyncMock()
    message.answer = AsyncMock()

    await main.main_message_handler(message)

    assert route.called
    assert route.calls.last.request.headers["Authorization"] == "Bearer secret-token"
    message.answer.assert_awaited_once_with("hi")


@pytest.mark.asyncio
async def test_bot_client_is_accepted_by_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """The headers the bot sends pass the API's own auth check."""
    from magda_agent import api

    monkeypatch.setenv("MAGDA_API_TOKEN", "secret-token")
    assert api._is_authorized_header(main._api_headers()["Authorization"])
