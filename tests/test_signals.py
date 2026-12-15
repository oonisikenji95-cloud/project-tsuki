"""app/signals.py の単体テスト（判定は純粋関数、ネットワーク不要）。"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from data import Stock
from signals import evaluate_signal, load_signal_config

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 13, 8, 0, tzinfo=JST)
STOCK = Stock(name="テスト銘柄", code="1111", department="jissen")


def make_df(closes, volumes=None):
    closes = [float(close) for close in closes]
    index = pd.date_range(end="2026-12-11", periods=len(closes), freq="B")
    if volumes is None:
        volumes = [10000] * len(closes)
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [close * 1.01 for close in closes],
            "Low": [close * 0.99 for close in closes],
            "Close": closes,
            "Volume": volumes,
        },
        index=index,
    )


def uptrend_df():
    # 小さな押し目を入れながら右肩上がりになる系列
    closes = [1000 + i * 4 + (i % 5) * 3 for i in range(120)]
    volumes = [10000] * 119 + [30000]
    return make_df(closes, volumes)


def downtrend_df():
    closes = [1600 - i * 4 - (i % 5) * 3 for i in range(120)]
    volumes = [10000] * 119 + [30000]
    return make_df(closes, volumes)


def strong_uptrend_drop_df():
    # 強い上昇トレンドのまま最終日だけ8%下落する系列
    closes = [1000 * (1.01**i) for i in range(120)]
    closes[-1] = closes[-2] * 0.92
    return make_df(closes, [10000] * 120)


def test_uptrend_is_buy_or_hold_with_reasons():
    signal = evaluate_signal(STOCK, uptrend_df(), now=NOW)

    assert signal.action in {"buy", "hold"}
    assert signal.score >= 10
    assert signal.label in {"買い増し候補", "保有継続寄り"}
    assert any("移動平均" in reason for reason in signal.reasons)
    assert signal.metrics["close"] > signal.metrics["ma25"]


def test_downtrend_is_caution_or_sell_with_reasons():
    signal = evaluate_signal(STOCK, downtrend_df(), now=NOW)

    assert signal.action in {"caution", "sell"}
    assert signal.score <= -10
    assert signal.label in {"注意", "売却検討"}
    assert any("移動平均" in reason for reason in signal.reasons)
    assert signal.metrics["close"] < signal.metrics["ma25"]


def test_insufficient_data_does_not_guess():
    signal = evaluate_signal(STOCK, make_df([1000.0, 1010.0]), now=NOW)

    assert signal.action == "insufficient"
    assert signal.label == "データ不足"
    assert signal.score == 0
    assert signal.agreement_label == "低"


def test_empty_data_is_insufficient():
    signal = evaluate_signal(STOCK, pd.DataFrame(), now=NOW)

    assert signal.action == "insufficient"
    assert "取得できていない" in signal.reasons[0]


def test_recent_disclosure_caps_buy_signal_until_reviewed():
    disclosure = SimpleNamespace(
        title="決算短信",
        published_at=NOW - timedelta(days=1),
        url="https://example.com/disclosure.pdf",
    )
    without = evaluate_signal(STOCK, uptrend_df(), disclosures=[], now=NOW)
    with_disclosure = evaluate_signal(
        STOCK, uptrend_df(), disclosures=[disclosure], now=NOW
    )

    # 開示内容の良し悪しは自動判定できないため点数には入れないが、
    # 内容確認までは「買い増し候補」判定を保留する
    assert with_disclosure.score <= 34
    assert with_disclosure.score <= without.score
    assert with_disclosure.action != "buy"
    assert any("適時開示1件" in reason for reason in with_disclosure.reasons)
    assert any("点数には含めていません" in reason for reason in with_disclosure.reasons)


def test_large_drop_caps_buy_signal_even_in_uptrend():
    df = strong_uptrend_drop_df()

    signal = evaluate_signal(STOCK, df, disclosures=[], now=NOW)

    # 過去の上昇トレンドが残っていても、急落直後は買い判定をしない
    assert signal.score <= 9
    assert signal.action in {"neutral", "caution", "sell"}
    assert any("急落直後" in reason for reason in signal.reasons)


def test_large_drop_with_disclosure_is_caution_or_worse():
    df = strong_uptrend_drop_df()
    disclosure = SimpleNamespace(
        title="決算短信",
        published_at=NOW - timedelta(days=1),
        url="https://example.com/disclosure.pdf",
    )

    signal = evaluate_signal(STOCK, df, disclosures=[disclosure], now=NOW)

    assert signal.score <= -10
    assert signal.action in {"caution", "sell"}
    assert any("適時開示と急落" in reason for reason in signal.reasons)


def test_scout_labels_differ_from_jissen():
    scout = Stock(name="候補銘柄", code="2222", department="scout")
    signal = evaluate_signal(scout, downtrend_df(), now=NOW)

    assert signal.label in {"注意", "見送り検討"}


def test_inverse_etf_note():
    inverse = Stock(
        name="日経平均ダブルインバース", code="1357", department="jissen"
    )
    signal = evaluate_signal(inverse, uptrend_df(), now=NOW)

    assert any("インバース型" in reason for reason in signal.reasons)


def test_leveraged_etf_note():
    leveraged = Stock(
        name="日経平均ブル2倍", code="1579", department="jissen"
    )
    signal = evaluate_signal(leveraged, uptrend_df(), now=NOW)

    assert any("レバレッジ型ETF" in reason for reason in signal.reasons)


def test_load_signal_config(tmp_path):
    path = tmp_path / "signals.yaml"
    path.write_text("buy_score: 40\nma_short_days: 20\n", encoding="utf-8")

    config = load_signal_config(path)

    assert config.buy_score == 40
    assert config.ma_short_days == 20
    assert config.sell_score == -35  # 未指定は既定値


def test_load_signal_config_invalid_thresholds_fall_back(tmp_path):
    path = tmp_path / "signals.yaml"
    path.write_text("buy_score: 0\nhold_score: 50\n", encoding="utf-8")

    config = load_signal_config(path)

    assert config.buy_score == 35
    assert config.hold_score == 10


def test_load_signal_config_missing_file_uses_defaults(tmp_path):
    config = load_signal_config(tmp_path / "missing.yaml")

    assert config.buy_score == 35
    assert config.ma_long_days == 75
