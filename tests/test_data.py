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

from data import (
    Stock,
    add_moving_averages,
    currency_for,
    fetch_history,
    is_japanese_code,
    load_watchlist,
    summarize,
    ticker_for,
)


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

    assert [s.code for s in jissen] == [
        "446A", "6532", "1579", "3778", "4755", "7011", "7012", "9984", "NVDA",
    ]
    # スカウト部門は一旦リセットして空
    assert scout == []
    # 1579 はETF（日経平均ダブルインバース）、NVDA は米国株
    assert any(s.name == "日経平均ダブルインバース" and s.code == "1579" for s in jissen)
    assert any(s.name == "エヌビディア" and s.code == "NVDA" for s in jissen)


def test_stock_ticker():
    assert Stock(name="テスト", code="446A", department="jissen").ticker == "446A.T"
    assert Stock(name="テスト", code="1579", department="jissen").ticker == "1579.T"
    # 米国株は .T を付けない
    assert Stock(name="エヌビディア", code="NVDA", department="jissen").ticker == "NVDA"


def test_japanese_code_and_currency():
    assert is_japanese_code("446A") is True
    assert is_japanese_code("1579") is True
    assert is_japanese_code("NVDA") is False
    assert ticker_for("9984") == "9984.T"
    assert ticker_for("NVDA") == "NVDA"
    assert currency_for("9984") == "JPY"
    assert currency_for("NVDA") == "USD"

    jp = Stock(name="テスト", code="9984", department="jissen")
    us = Stock(name="エヌビディア", code="NVDA", department="jissen")
    assert jp.is_japanese is True and jp.currency_label == "円"
    assert us.is_japanese is False and us.currency_label == "ドル"
    assert jp.format_price(2887) == "2,887円"
    assert jp.format_change(-278) == "-278円"
    assert us.format_price(127.53) == "127.53ドル"
    assert us.format_change(1.2) == "+1.20ドル"
    assert us.format_price(None) == "―"
    # ETFのように円で小数になる価格は小数1桁まで表示
    assert jp.format_price(554.2) == "554.2円"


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


def test_fetch_history_us_stock_mock():
    fake_df = make_df([120.0, 127.53])
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = fake_df

    with patch("yfinance.Ticker", return_value=mock_ticker) as mock_cls:
        result = fetch_history("NVDA")

    mock_cls.assert_called_once_with("NVDA")  # .T を付けない
    assert result["Close"].iloc[-1] == 127.53
