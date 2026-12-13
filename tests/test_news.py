"""app/news.py の単体テスト。

外部取得はモックし、ネットワークを使わずに実行できます。
実行方法: python -m pytest tests/
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from news import (
    JST,
    NewsItem,
    fetch_disclosures,
    fetch_news,
    parse_tdnet,
    parse_yfinance_news,
)

NOW = datetime(2026, 12, 13, 8, 0, tzinfo=JST)


# --- 新着判定 ---


def test_is_recent():
    recent = NewsItem("t", NOW - timedelta(days=2), "s", "https://example.com", "news")
    old = NewsItem("t", NOW - timedelta(days=10), "s", "https://example.com", "news")
    unknown = NewsItem("t", None, "s", "https://example.com", "news")

    assert recent.is_recent(days=3, now=NOW) is True
    assert old.is_recent(days=3, now=NOW) is False
    assert unknown.is_recent(days=3, now=NOW) is False


# --- ニュースのパース ---


def test_parse_yfinance_news_new_format():
    raw = [
        {
            "id": "1",
            "content": {
                "title": "新しいニュース",
                "pubDate": "2026-12-12T01:00:00Z",
                "provider": {"displayName": "Example News"},
                "canonicalUrl": {"url": "https://example.com/new"},
            },
        },
        {
            "id": "2",
            "content": {
                "title": "古いニュース",
                "pubDate": "2026-12-01T01:00:00Z",
                "provider": {"displayName": "Example News"},
                "clickThroughUrl": {"url": "https://example.com/old"},
            },
        },
    ]
    items = parse_yfinance_news(raw, code="9434")

    assert [i.title for i in items] == ["新しいニュース", "古いニュース"]  # 新しい順
    assert items[0].source == "Example News"
    assert items[0].url == "https://example.com/new"
    assert items[0].code == "9434"
    # UTC 01:00 は JST 10:00
    assert items[0].published_at == datetime(2026, 12, 12, 10, 0, tzinfo=JST)


def test_parse_yfinance_news_old_format():
    raw = [
        {
            "title": "旧形式ニュース",
            "publisher": "Old Publisher",
            "link": "https://example.com/old-format",
            "providerPublishTime": 1765000000,
        }
    ]
    items = parse_yfinance_news(raw, code="3778")

    assert len(items) == 1
    assert items[0].source == "Old Publisher"
    assert items[0].published_at is not None
    assert items[0].published_at.tzinfo is not None


def test_parse_yfinance_news_skips_incomplete():
    raw = [
        {"content": {"title": "リンクなし"}},
        {"content": {"canonicalUrl": {"url": "https://example.com"}}},
        "not-a-dict",
        None,
    ]
    assert parse_yfinance_news(raw) == []
    assert parse_yfinance_news(None) == []
    assert parse_yfinance_news([]) == []


def test_fetch_news_mock():
    mock_ticker = MagicMock()
    mock_ticker.get_news.return_value = [
        {
            "content": {
                "title": "モックニュース",
                "pubDate": "2026-12-12T00:00:00Z",
                "provider": {"displayName": "Mock"},
                "canonicalUrl": {"url": "https://example.com/mock"},
            }
        }
    ]
    with patch("yfinance.Ticker", return_value=mock_ticker) as mock_cls:
        items = fetch_news("9434")

    mock_cls.assert_called_once_with("9434.T")
    assert len(items) == 1
    assert items[0].title == "モックニュース"


def test_fetch_news_failure_returns_none():
    with patch("yfinance.Ticker", side_effect=RuntimeError("network error")):
        assert fetch_news("9434") is None


def test_fetch_news_empty_returns_empty_list():
    mock_ticker = MagicMock()
    mock_ticker.get_news.return_value = []
    with patch("yfinance.Ticker", return_value=mock_ticker):
        assert fetch_news("9434") == []


# --- 適時開示のパース ---


TDNET_PAYLOAD = {
    "total_count": 3,
    "items": [
        {
            "id": "1",
            "pubdate": "2026-11-09 15:30:00",
            "company_code": "94340",
            "company_name": "ソフトバンク",
            "title": "決算短信",
            "document_url": "https://www.release.tdnet.info/inbs/example1.pdf",
        },
        {
            "id": "2",
            "pubdate": "2026-12-10 16:00:00",
            "company_code": "446A0",
            "company_name": "ノースサンド",
            "title": "業績予想の修正に関するお知らせ",
            "document_url": "https://www.release.tdnet.info/inbs/example2.pdf",
        },
        {
            "id": "3",
            "pubdate": "2026-12-01 15:00:00",
            "company_code": "94340",
            "company_name": "ソフトバンク",
            "title": "リンクなし開示",
            "document_url": None,
        },
    ],
}


def test_parse_tdnet_json2():
    items = parse_tdnet(TDNET_PAYLOAD)

    assert len(items) == 2  # リンクなしは除外
    assert items[0].title == "業績予想の修正に関するお知らせ"  # 新しい順
    assert items[0].code == "446A"  # 5桁コードを4桁に戻す
    assert items[1].code == "9434"
    assert items[0].source == "TDnet適時開示"
    assert items[0].kind == "disclosure"
    assert items[0].published_at == datetime(2026, 12, 10, 16, 0, tzinfo=JST)


def test_parse_tdnet_json_nested():
    payload = {"items": [{"TDnet": TDNET_PAYLOAD["items"][0]}]}
    items = parse_tdnet(payload)
    assert len(items) == 1
    assert items[0].code == "9434"


def test_parse_tdnet_empty():
    assert parse_tdnet(None) == []
    assert parse_tdnet({}) == []
    assert parse_tdnet({"items": []}) == []


def _mock_urlopen(payload):
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    context = MagicMock()
    context.__enter__.return_value = response
    context.__exit__.return_value = False
    return context


def test_fetch_disclosures_mock_groups_by_code():
    with patch("news.urllib.request.urlopen", return_value=_mock_urlopen(TDNET_PAYLOAD)) as mock_open:
        grouped = fetch_disclosures(["9434", "446A", "3778"])

    # 複数銘柄を1リクエストで取得していること
    assert mock_open.call_count == 1
    request = mock_open.call_args[0][0]
    assert "9434-446A-3778" in request.full_url

    assert len(grouped["9434"]) == 1
    assert len(grouped["446A"]) == 1
    assert grouped["3778"] == []  # 0件でもキーはある


def test_fetch_disclosures_failure_returns_none():
    with patch("news.urllib.request.urlopen", side_effect=OSError("network error")):
        assert fetch_disclosures(["9434"]) is None


def test_fetch_disclosures_no_codes():
    assert fetch_disclosures([]) == {}


def test_fetch_news_us_stock_mock():
    mock_ticker = MagicMock()
    mock_ticker.get_news.return_value = [
        {
            "content": {
                "title": "NVIDIA news",
                "pubDate": "2026-12-12T00:00:00Z",
                "provider": {"displayName": "Mock"},
                "canonicalUrl": {"url": "https://example.com/nvda"},
            }
        }
    ]
    with patch("yfinance.Ticker", return_value=mock_ticker) as mock_cls:
        items = fetch_news("NVDA")

    mock_cls.assert_called_once_with("NVDA")  # 米国株は .T を付けない
    assert len(items) == 1
    assert items[0].code == "NVDA"


def test_fetch_disclosures_skips_us_stock():
    with patch(
        "news.urllib.request.urlopen", return_value=_mock_urlopen(TDNET_PAYLOAD)
    ) as mock_open:
        grouped = fetch_disclosures(["446A", "NVDA"])

    # TDnet へは日本株だけを問い合わせ、NVDA は空リストでエラーにしない
    request = mock_open.call_args[0][0]
    assert "446A" in request.full_url
    assert "NVDA" not in request.full_url
    assert len(grouped["446A"]) == 1
    assert grouped["NVDA"] == []


def test_fetch_disclosures_us_stock_only_no_request():
    with patch("news.urllib.request.urlopen") as mock_open:
        grouped = fetch_disclosures(["NVDA"])

    mock_open.assert_not_called()
    assert grouped == {"NVDA": []}
