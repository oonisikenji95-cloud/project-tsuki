"""app/data.py の単体テスト。

データ取得はモックし、ネットワークを使わずに実行できます。
実行方法: python -m pytest tests/
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from data import Stock, add_moving_averages, fetch_history, load_watchlist, summarize


def make_df(closes, volumes=None):
    index = pd.bdate_range("2026-12-01", periods=len(closes))
    if volumes is None:
        volumes = [1000] * len(closes)
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": volumes,
        },
        index=index,
    )


# --- 監視銘柄リスト ---


def test_load_watchlist_departments():
    stocks = load_watchlist()
    jissen = [s for s in stocks if s.department == "jissen"]
    scout = [s for s in stocks if s.department == "scout"]

    assert [s.code for s in jissen] == ["446A", "3778", "9434"]
    assert [s.code for s in scout] == ["1969", "3153", "278A", "3968"]
    # テラドローンがスカウト部門に入っていること
    assert any(s.name == "テラドローン" for s in scout)


def test_stock_ticker():
    assert Stock(name="テスト", code="446A", department="jissen").ticker == "446A.T"


# --- 集計 ---


def test_summarize_basic():
    df = make_df([100, 110], volumes=[1000, 1500])
    result = summarize(df)

    assert result["close"] == 110
    assert result["prev_close"] == 100
    assert result["change"] == 10
    assert result["change_pct"] == pytest.approx(10.0)
    assert result["volume"] == 1500
    assert result["volume_change_pct"] == pytest.approx(50.0)


def test_summarize_down():
    df = make_df([200, 190], volumes=[2000, 1000])
    result = summarize(df)

    assert result["change"] == -10
    assert result["change_pct"] == pytest.approx(-5.0)
    assert result["volume_change_pct"] == pytest.approx(-50.0)


def test_summarize_single_row():
    result = summarize(make_df([100]))
    assert result["close"] == 100
    assert result["change"] is None
    assert result["change_pct"] is None


def test_summarize_empty():
    assert summarize(pd.DataFrame()) is None
    assert summarize(None) is None


# --- 移動平均 ---


def test_add_moving_averages():
    df = make_df(list(range(1, 101)))  # 終値 1..100
    result = add_moving_averages(df)

    assert "MA25" in result.columns
    assert "MA75" in result.columns
    # 最終日の25日平均 = 76..100 の平均 = 88
    assert result["MA25"].iloc[-1] == pytest.approx(88.0)
    # データ不足の期間は NaN
    assert pd.isna(result["MA75"].iloc[0])


# --- データ取得（モック） ---


def test_fetch_history_mock():
    fake_df = make_df([100, 110])
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = fake_df

    with patch("yfinance.Ticker", return_value=mock_ticker) as mock_cls:
        result = fetch_history("3778")

    mock_cls.assert_called_once_with("3778.T")
    assert len(result) == 2
    assert result["Close"].iloc[-1] == 110


def test_fetch_history_failure_returns_empty():
    with patch("yfinance.Ticker", side_effect=RuntimeError("network error")):
        result = fetch_history("3778")
    assert result.empty


def test_fetch_history_empty_result():
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = pd.DataFrame()

    with patch("yfinance.Ticker", return_value=mock_ticker):
        result = fetch_history("9999")
    assert result.empty
