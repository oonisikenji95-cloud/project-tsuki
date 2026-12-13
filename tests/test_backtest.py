"""app/backtest.py の単体テスト（ネットワーク不要）。"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import backtest
from backtest import (
    BacktestConfig,
    SignalObservation,
    build_markdown,
    generate_observations,
    load_backtest_config,
    run_backtest,
    score_correlations,
    simulate_strategy,
    summarize_events,
)
from data import Stock

STOCK = Stock(name="テスト銘柄", code="1111", department="jissen")


def make_df(closes, opens=None, volumes=None):
    closes = [float(close) for close in closes]
    if opens is None:
        opens = closes
    if volumes is None:
        volumes = [10000] * len(closes)
    index = pd.date_range(end="2026-12-11", periods=len(closes), freq="B")
    return pd.DataFrame(
        {
            "Open": [float(value) for value in opens],
            "High": [close * 1.01 for close in closes],
            "Low": [close * 0.99 for close in closes],
            "Close": closes,
            "Volume": volumes,
        },
        index=index,
    )


def uptrend_df(days=160):
    closes = [1000 + i * 4 + (i % 5) * 3 for i in range(days)]
    return make_df(closes)


def observation(date, action, score=0, returns=None):
    return SignalObservation(
        code=STOCK.code,
        name=STOCK.name,
        department=STOCK.department,
        date=pd.Timestamp(date),
        action=action,
        label=action,
        score=score,
        forward_returns=returns or {},
    )


def test_generate_observations_uses_only_past_data():
    df = uptrend_df()
    seen_lengths = []

    def fake_evaluate(stock, history, disclosures=None, config=None):
        seen_lengths.append(len(history))
        return SimpleNamespace(action="hold", label="保有継続寄り", score=20)

    config = BacktestConfig(warmup_days=80, horizons=(1, 5, 20))
    with patch.object(backtest, "evaluate_signal", side_effect=fake_evaluate):
        observations = generate_observations(STOCK, df, config=config)

    # 最初の判定は80日分のデータだけを使い、最終日は翌日始値が無いので除く
    assert seen_lengths[0] == 80
    assert seen_lengths[-1] == len(df) - 1
    assert len(observations) == len(df) - 80
    assert observations[0].date == df.index[79].normalize()


def test_forward_return_enters_next_open_and_exits_horizon_close():
    closes = [100.0] * 90
    opens = [100.0] * 90
    # シグナル日 index=79、翌日始値=100、5日後終値 index=84 を110にする
    closes[84] = 110.0
    df = make_df(closes, opens=opens)

    def fake_evaluate(stock, history, disclosures=None, config=None):
        return SimpleNamespace(action="buy", label="買い増し候補", score=40)

    config = BacktestConfig(warmup_days=80, horizons=(1, 5))
    with patch.object(backtest, "evaluate_signal", side_effect=fake_evaluate):
        observations = generate_observations(STOCK, df, config=config)

    assert observations[0].forward_returns[1] == 0.0
    assert abs(observations[0].forward_returns[5] - 10.0) < 1e-9


def test_summarize_events_and_correlation():
    observations = [
        observation("2026-01-05", "buy", score=50, returns={5: 10.0}),
        observation("2026-01-06", "buy", score=40, returns={5: -2.0}),
        observation("2026-01-07", "sell", score=-50, returns={5: -8.0}),
        observation("2026-01-08", "sell", score=-40, returns={5: 0.0}),
    ]

    summaries = summarize_events(observations, horizons=(5,))
    by_action = {summary.action: summary for summary in summaries}
    correlations = score_correlations(observations, horizons=(5,))

    assert by_action["buy"].count == 2
    assert by_action["buy"].mean_pct == 4.0
    assert by_action["buy"].median_pct == 4.0
    assert by_action["buy"].win_rate_pct == 50.0
    assert by_action["sell"].mean_pct == -4.0
    assert by_action["neutral"].count == 0
    assert correlations[5] > 0


def test_strategy_hysteresis_and_transaction_cost():
    # 価格は毎日1%上昇。判定は 保有→様子見（維持）→現金化→様子見（維持）
    closes = [100 * (1.01**i) for i in range(90)]
    df = make_df(closes, opens=closes)
    dates = df.index
    observations = [
        observation(dates[79], "hold"),
        observation(dates[80], "neutral"),
        observation(dates[81], "caution"),
        observation(dates[82], "neutral"),
    ]
    config = BacktestConfig(warmup_days=80, transaction_cost_bps=100)

    result = simulate_strategy(STOCK, df, observations, config=config)

    # 最初の2区間だけ保有し、買うときと売るときに各1%のコストがかかる
    assert result.trades == 2
    assert abs(result.exposure_pct - (2 / 9 * 100)) < 1e-9
    expected = (1.01 * 0.99) * 1.01 * 0.99 - 1
    assert abs(result.total_return_pct - expected * 100) < 1e-9
    assert result.buy_hold_return_pct > result.total_return_pct


def test_run_backtest_and_markdown():
    config = BacktestConfig(warmup_days=80, horizons=(1, 5, 20))
    result = run_backtest([STOCK], {STOCK.code: uptrend_df()}, config=config)
    text = build_markdown(result, [STOCK])

    assert result.observations
    assert result.strategy_results[0].trading_days > 0
    assert result.portfolio_result is not None
    assert "判定別の将来リターン" in text
    assert "簡易ストラテジー vs 買い持ち" in text
    assert "先読みなし" in text
    assert "開示直後の買い候補保留は再現していません" in text
    assert "銘柄選択の偏り" in text


def test_unadjusted_split_and_one_day_scale_error_are_repaired():
    # 100分割前の価格が未調整で、分割翌日だけさらに1/100で記録された系列
    closes = [30000.0] * 90 + [310.0, 3.1, 320.0, 330.0]
    volumes = [1000] * 90 + [100000, 10000000, 100000, 100000]
    df = make_df(closes, opens=closes, volumes=volumes)
    config = BacktestConfig(warmup_days=80, horizons=(1, 5, 20))

    result = run_backtest([STOCK], {STOCK.code: df}, config=config)
    text = build_markdown(result, [STOCK])

    assert len(result.data_quality_notes[STOCK.code]) == 2
    assert "データ品質の補正" in text
    # 補正後は買い持ちリターンが架空の-99%や+9,000%にならない
    assert abs(result.strategy_results[0].buy_hold_return_pct - 10.0) < 1e-9


def test_insufficient_history_returns_empty_result():
    config = BacktestConfig(warmup_days=80)
    result = run_backtest(
        [STOCK], {STOCK.code: make_df([100.0] * 30)}, config=config
    )

    assert result.observations == []
    assert result.strategy_results[0].trading_days == 0
    assert result.portfolio_result is None


def test_load_backtest_config(tmp_path):
    path = tmp_path / "backtest.yaml"
    path.write_text(
        "period: 2y\nwarmup_days: 90\nhorizons: [20, 5, 5]\n"
        "transaction_cost_bps: 25\n",
        encoding="utf-8",
    )

    config = load_backtest_config(path)

    assert config.period == "2y"
    assert config.warmup_days == 90
    assert config.horizons == (5, 20)
    assert config.transaction_cost_bps == 25


def test_load_backtest_config_missing_file_uses_defaults(tmp_path):
    config = load_backtest_config(tmp_path / "missing.yaml")

    assert config.period == "5y"
    assert config.horizons == (1, 5, 20)
    assert config.transaction_cost_bps == 10
