"""app/report.py の単体テスト（まとめ生成は純粋関数、ネットワーク不要）。"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from alerts import Alert
from data import Stock
from news import NewsItem
from report import build_report, load_env_file, main

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 13, 8, 0, tzinfo=JST)

STOCKS = [
    Stock(name="実戦銘柄", code="1111", department="jissen"),
    Stock(name="スカウト銘柄", code="2222", department="scout"),
    Stock(name="取得失敗銘柄", code="3333", department="scout"),
]


def make_df(closes, volumes):
    index = pd.date_range(end="2026-12-11", periods=len(closes), freq="B")
    return pd.DataFrame({"Close": closes, "Volume": volumes}, index=index)


HISTORIES = {
    "1111": make_df([1000.0, 1060.0], [10000, 30000]),
    "2222": make_df([500.0, 495.0], [20000, 18000]),
    "3333": pd.DataFrame(),
}


def test_build_report_contains_sections():
    alerts = [
        Alert(
            code="1111", name="実戦銘柄", department="jissen",
            kind="price_move", message="株価が前日比 +6.00% と大きく上昇しています",
        )
    ]
    disclosures = {
        "1111": [
            NewsItem(
                "決算短信", NOW - timedelta(days=1), "TDnet適時開示",
                "https://example.com/1.pdf", "disclosure", code="1111",
            )
        ],
        "2222": [],
        "3333": [],
    }
    news = {
        "2222": [
            NewsItem(
                "新製品ニュース", NOW - timedelta(hours=12), "Example News",
                "https://example.com/news", "news", code="2222",
            ),
            NewsItem(
                "古いニュース", NOW - timedelta(days=30), "Example News",
                "https://example.com/old", "news", code="2222",
            ),
        ]
    }
    text = build_report(
        STOCKS, HISTORIES, news_by_code=news,
        disclosures_by_code=disclosures, alerts=alerts, now=NOW,
    )

    assert "朝のまとめ" in text
    assert "2026-12-11" in text  # 終値の日付
    assert "## ⚠️ 警告" in text
    assert "## 🧭 売買シグナル（参考）" in text
    assert "発注は行いません" in text
    assert "実戦銘柄（1111／実戦部門）" in text
    assert "⚠️ 実戦銘柄" in text  # 一覧でも警告銘柄が目立つ
    assert "1,060" in text
    assert "+60円（+6.00%）" in text
    assert "30,000" in text
    assert "取得できませんでした" in text
    assert "決算短信" in text
    assert "新製品ニュース" in text
    assert "古いニュース" not in text  # 直近3日以外は載せない
    assert "自己責任" in text


def test_build_report_no_alerts_no_news():
    text = build_report(
        STOCKS, HISTORIES, news_by_code={}, disclosures_by_code={}, alerts=[], now=NOW
    )
    assert "警告はありませんでした" in text
    assert "新着はありませんでした" in text


def test_build_report_disclosure_fetch_failure():
    text = build_report(
        STOCKS, HISTORIES, news_by_code={}, disclosures_by_code=None, alerts=[], now=NOW
    )
    # 開示取得失敗（None）でも落ちず、まとめが生成される
    assert "朝のまとめ" in text
    assert "適時開示を取得できませんでした" in text


def test_load_env_file(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "# コメント\nTSUKI_WEBHOOK_URL=https://example.com/hook\nEXISTING=from-file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TSUKI_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("EXISTING", "from-env")
    load_env_file(env_path)
    import os

    assert os.environ["TSUKI_WEBHOOK_URL"] == "https://example.com/hook"
    assert os.environ["EXISTING"] == "from-env"  # 既存の環境変数は上書きしない


def test_main_no_notify(capsys):
    with patch("report.collect_and_build", return_value="まとめ本文\n"), patch(
        "report.send_notifications"
    ) as mock_send, patch("report.load_env_file"):
        assert main(["--no-notify"]) == 0
    mock_send.assert_not_called()
    assert "まとめ本文" in capsys.readouterr().out


def test_main_sends_when_configured(capsys):
    from notify import NotifyResult

    with patch("report.collect_and_build", return_value="まとめ本文\n"), patch(
        "report.send_notifications", return_value=[NotifyResult("webhook", True)]
    ) as mock_send, patch("report.load_env_file"):
        assert main([]) == 0
    mock_send.assert_called_once_with("まとめ本文\n")


def test_build_report_us_stock_and_empty_scout():
    stocks = [
        Stock(name="エヌビディア", code="NVDA", department="jissen"),
        Stock(name="ノースサンド", code="446A", department="jissen"),
    ]
    histories = {
        "NVDA": make_df([120.0, 127.53], [1000000, 1200000]),
        "446A": make_df([3165.0, 2887.0], [10000, 30000]),
    }
    text = build_report(
        stocks, histories, news_by_code={}, disclosures_by_code={"NVDA": [], "446A": []},
        alerts=[], now=NOW,
    )

    # 米国株はドル表示（小数2桁）、日本株は円表示
    assert "127.53ドル" in text
    assert "+7.53ドル" in text
    assert "2,887円" in text
    # スカウト部門が空でも部門見出しと空表示が出て、落ちない
    assert "## スカウト部門" in text
    assert "銘柄が登録されていません" in text
