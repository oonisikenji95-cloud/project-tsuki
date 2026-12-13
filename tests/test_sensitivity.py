"""app/sensitivity.py の単体テスト（ネットワーク不要）。"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from backtest import BacktestConfig, SignalObservation
from data import Stock
from sensitivity import (
    adjusted_score,
    build_markdown,
    run_sensitivity,
    summarize_threshold_events,
)
from signals import SignalConfig

STOCK = Stock(name="テスト銘柄", code="1111", department="jissen")


def make_df(closes):
    closes = [float(close) for close in closes]
    index = pd.date_range(end="2026-12-11", periods=len(closes), freq="B")
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [close * 1.01 for close in closes],
            "Low": [close * 0.99 for close in closes],
            "Close": closes,
            "Volume": [10000] * len(closes),
        },
        index=index,
    )


def observation(score, raw_score=None, change_pct=0.0, returns=None):
    return SignalObservation(
        code=STOCK.code,
        name=STOCK.name,
        department=STOCK.department,
        date=pd.Timestamp("2026-01-05"),
        action="neutral",
        label="様子見",
        score=score,
        forward_returns=returns or {},
        raw_score=score if raw_score is None else raw_score,
        change_pct=change_pct,
    )


def test_adjusted_score_reapplies_safety_caps():
    # 急落直後は入口しきい値の1点下まで制限される
    drop = observation(score=9, raw_score=60, change_pct=-8.0)
    assert adjusted_score(drop, buy_score=35, hold_score=10, caution_score=-10) == 9
    assert adjusted_score(drop, buy_score=35, hold_score=20, caution_score=-10) == 19

    # 急騰直後は買いしきい値の1点下まで制限される
    surge = observation(score=34, raw_score=60, change_pct=9.0)
    assert adjusted_score(surge, buy_score=35, hold_score=10, caution_score=-10) == 34
    assert adjusted_score(surge, buy_score=25, hold_score=10, caution_score=-10) == 24


def test_threshold_event_summaries():
    observations = [
        observation(50, returns={5: 10.0, 20: 20.0}),
        observation(30, returns={5: 0.0, 20: 10.0}),
        observation(-40, returns={5: -10.0, 20: -20.0}),
    ]
    config = SignalConfig()

    buy = summarize_threshold_events(observations, (35, 25), "buy", config)
    sell = summarize_threshold_events(observations, (-35,), "sell", config)

    assert buy[0].count == 1
    assert buy[0].mean_20d_pct == 20.0
    assert buy[1].count == 2
    assert buy[1].mean_20d_pct == 15.0
    assert sell[0].count == 1
    assert sell[0].mean_20d_pct == -20.0


def test_run_sensitivity_and_markdown():
    closes = [1000 + i * 4 + (i % 5) * 3 for i in range(160)]
    config = BacktestConfig(warmup_days=80, horizons=(1, 5, 20))

    result = run_sensitivity(
        [STOCK], {STOCK.code: make_df(closes)}, config=config
    )
    text = build_markdown(result, [STOCK])

    assert result.observations
    assert result.strategy_grid
    # 現在の入口+10・出口-10の組み合わせが含まれる
    assert any(
        item.entry_threshold == 10 and item.exit_threshold == -10
        for item in result.strategy_grid
    )
    # 出口が入口以上の組み合わせは含まない
    assert all(
        item.exit_threshold < item.entry_threshold
        for item in result.strategy_grid
    )
    assert all(item.neighbor_sharpe is not None for item in result.strategy_grid)
    assert "スコア帯ごとの将来リターン" in text
    assert "入口×出口 総リターン" in text
    assert "近傍平均シャープ" in text
    assert "過剰適合" in text
