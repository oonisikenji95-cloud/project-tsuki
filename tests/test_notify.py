"""app/notify.py の単体テスト（送信はモック、ネットワーク不要）。"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from notify import LINE_PUSH_URL, send_line, send_notifications, send_webhook


def mock_opener():
    response = MagicMock()
    response.read.return_value = b"{}"
    context = MagicMock()
    context.__enter__.return_value = response
    context.__exit__.return_value = False
    return MagicMock(return_value=context)


def test_no_config_sends_nothing():
    opener = mock_opener()
    results = send_notifications("まとめ", env={}, opener=opener)
    assert results == []
    opener.assert_not_called()


def test_webhook_only():
    opener = mock_opener()
    results = send_notifications(
        "まとめ本文", env={"TSUKI_WEBHOOK_URL": "https://example.com/hook"}, opener=opener
    )
    assert len(results) == 1
    assert results[0].channel == "webhook"
    assert results[0].ok is True
    request = opener.call_args[0][0]
    assert request.full_url == "https://example.com/hook"
    assert json.loads(request.data.decode("utf-8")) == {"text": "まとめ本文"}


def test_line_only():
    opener = mock_opener()
    env = {"LINE_CHANNEL_ACCESS_TOKEN": "dummy-token", "LINE_USER_ID": "U123"}
    results = send_notifications("まとめ本文", env=env, opener=opener)
    assert len(results) == 1
    assert results[0].channel == "line"
    assert results[0].ok is True
    request = opener.call_args[0][0]
    assert request.full_url == LINE_PUSH_URL
    assert request.headers.get("Authorization") == "Bearer dummy-token"
    body = json.loads(request.data.decode("utf-8"))
    assert body["to"] == "U123"
    assert body["messages"] == [{"type": "text", "text": "まとめ本文"}]


def test_line_requires_both_token_and_id():
    opener = mock_opener()
    results = send_notifications(
        "x", env={"LINE_CHANNEL_ACCESS_TOKEN": "dummy"}, opener=opener
    )
    assert results == []
    opener.assert_not_called()


def test_both_channels():
    opener = mock_opener()
    env = {
        "TSUKI_WEBHOOK_URL": "https://example.com/hook",
        "LINE_CHANNEL_ACCESS_TOKEN": "dummy-token",
        "LINE_USER_ID": "U123",
    }
    results = send_notifications("x", env=env, opener=opener)
    assert [r.channel for r in results] == ["webhook", "line"]
    assert all(r.ok for r in results)


def test_failure_does_not_raise():
    opener = MagicMock(side_effect=OSError("network error"))
    result = send_webhook("x", "https://example.com/hook", opener=opener)
    assert result.ok is False
    assert "network error" in result.detail

    result = send_line("x", "dummy", "U123", opener=opener)
    assert result.ok is False


def test_line_text_truncated():
    opener = mock_opener()
    send_line("あ" * 6000, "dummy", "U123", opener=opener)
    body = json.loads(opener.call_args[0][0].data.decode("utf-8"))
    assert len(body["messages"][0]["text"]) == 5000
