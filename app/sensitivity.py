"""Project 月 売買シグナル しきい値感度分析。

バックテストで得た各日の素スコア（安全装置適用前）を使い、
判定しきい値を変えた場合に結果がどう変わるかを調べます。

重要な前提:
- 「買い候補」しきい値（buy_score）と「売却検討」しきい値（sell_score）は
  ラベルの強さだけを変え、簡易ストラテジーの保有・現金化には影響しません。
- ストラテジーに効くのは、保有に入る境界（hold_score＝入口）と、
  現金化する境界（caution_score＝出口）です。そのため感度分析では
  入口・出口の組み合わせを格子状に検証します。
- 過去の適時開示は使わないため、開示直後の買い候補保留は再現しません。
  急落・急騰直後の安全装置は、素スコアと前日比から再現します。
- 最も成績の良い組み合わせを選ぶための道具ではありません。
  近くのしきい値でも似た結果になる「安定した範囲」があるかを見るための分析です。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest import (  # noqa: E402
    BacktestConfig,
    SignalObservation,
    _clean_history_with_notes,
    _date_text,
    _fmt_number,
    _fmt_pct,
    _normalized_date,
    _total_return_pct,
    generate_observations,
    load_backtest_config,
    portfolio_result,
    simulate_strategy,
)
from data import Stock, fetch_history, load_watchlist  # noqa: E402
from signals import SignalConfig, load_signal_config  # noqa: E402

DEFAULT_BUY_THRESHOLDS = (15, 20, 25, 30, 35, 40, 45, 50, 60)
DEFAULT_SELL_THRESHOLDS = (-60, -50, -45, -40, -35, -30, -25, -20, -15)
DEFAULT_ENTRY_THRESHOLDS = (-20, -10, 0, 10, 20, 30, 40)
DEFAULT_EXIT_THRESHOLDS = (-50, -40, -30, -20, -10, 0, 10)
SCORE_BUCKETS = (
    ("50以上", 50, 100),
    ("35〜49", 35, 49),
    ("10〜34", 10, 34),
    ("-9〜9", -9, 9),
    ("-34〜-10", -34, -10),
    ("-35以下", -100, -35),
)


@dataclass
class ThresholdEventSummary:
    """しきい値を満たした観測の将来リターン集計。"""

    threshold: int
    count: int
    share_pct: float | None
    mean_5d_pct: float | None
    median_5d_pct: float | None
    win_rate_5d_pct: float | None
    mean_20d_pct: float | None
    median_20d_pct: float | None
    win_rate_20d_pct: float | None


@dataclass
class ScoreBucketSummary:
    """スコア帯ごとの将来リターン集計。"""

    label: str
    count: int
    mean_5d_pct: float | None
    median_5d_pct: float | None
    mean_20d_pct: float | None
    median_20d_pct: float | None
    win_rate_20d_pct: float | None


@dataclass
class StrategySensitivity:
    """入口・出口しきい値の組み合わせごとのストラテジー結果。"""

    entry_threshold: int
    exit_threshold: int
    total_return_pct: float | None
    cagr_pct: float | None
    max_drawdown_pct: float | None
    sharpe: float | None
    exposure_pct: float | None
    trades: int
    first_half_return_pct: float | None
    second_half_return_pct: float | None
    neighbor_sharpe: float | None = None


@dataclass
class SensitivityResult:
    """感度分析全体の結果。"""

    config: BacktestConfig
    signal_config: SignalConfig
    observations: list[SignalObservation]
    score_buckets: list[ScoreBucketSummary]
    buy_thresholds: list[ThresholdEventSummary]
    sell_thresholds: list[ThresholdEventSummary]
    strategy_grid: list[StrategySensitivity]
    data_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp, int]]
    data_quality_notes: dict[str, list[str]] = field(default_factory=dict)


def adjusted_score(
    observation: SignalObservation,
    buy_score: int,
    hold_score: int,
    caution_score: int,
    large_move_pct: float = 5.0,
) -> int:
    """素スコアに安全装置を再適用し、指定しきい値でのスコアを求める。

    適時開示による制限は過去データが無いため再現しません。
    caution_score は、開示が無いバックテストではスコア自体には影響しませんが、
    将来の拡張と引数の意味を明確にするため受け取ります。
    """
    del caution_score
    raw_score = (
        observation.raw_score
        if observation.raw_score is not None
        else observation.score
    )
    change_pct = observation.change_pct or 0.0
    large_move = abs(large_move_pct)
    if change_pct <= -large_move:
        return min(raw_score, hold_score - 1)
    if change_pct >= large_move + 3 and raw_score >= buy_score:
        return min(raw_score, buy_score - 1)
    return raw_score


def _return_stats(
    observations: list[SignalObservation], horizon: int
) -> tuple[float | None, float | None, float | None]:
    returns = [
        obs.forward_returns[horizon]
        for obs in observations
        if horizon in obs.forward_returns
    ]
    if not returns:
        return None, None, None
    series = pd.Series(returns, dtype=float)
    return (
        float(series.mean()),
        float(series.median()),
        float((series > 0).mean() * 100),
    )


def summarize_score_buckets(
    observations: list[SignalObservation],
) -> list[ScoreBucketSummary]:
    """現在のスコア帯ごとに将来リターンを集計する。"""
    summaries: list[ScoreBucketSummary] = []
    for label, lower, upper in SCORE_BUCKETS:
        selected = [obs for obs in observations if lower <= obs.score <= upper]
        mean_5d, median_5d, _ = _return_stats(selected, 5)
        mean_20d, median_20d, win_20d = _return_stats(selected, 20)
        summaries.append(
            ScoreBucketSummary(
                label=label,
                count=len(selected),
                mean_5d_pct=mean_5d,
                median_5d_pct=median_5d,
                mean_20d_pct=mean_20d,
                median_20d_pct=median_20d,
                win_rate_20d_pct=win_20d,
            )
        )
    return summaries


def summarize_threshold_events(
    observations: list[SignalObservation],
    thresholds: tuple[int, ...],
    side: str,
    signal_config: SignalConfig,
) -> list[ThresholdEventSummary]:
    """買い／売却しきい値を変えた場合の将来リターンを集計する。"""
    summaries: list[ThresholdEventSummary] = []
    total = len(observations)
    for threshold in thresholds:
        if side == "buy":
            selected = [
                obs
                for obs in observations
                if adjusted_score(
                    obs,
                    buy_score=threshold,
                    hold_score=signal_config.hold_score,
                    caution_score=signal_config.caution_score,
                    large_move_pct=signal_config.large_move_pct,
                )
                >= threshold
            ]
        elif side == "sell":
            selected = [
                obs
                for obs in observations
                if adjusted_score(
                    obs,
                    buy_score=signal_config.buy_score,
                    hold_score=signal_config.hold_score,
                    caution_score=signal_config.caution_score,
                    large_move_pct=signal_config.large_move_pct,
                )
                <= threshold
            ]
        else:
            raise ValueError("side は buy か sell を指定してください")

        mean_5d, median_5d, win_5d = _return_stats(selected, 5)
        mean_20d, median_20d, win_20d = _return_stats(selected, 20)
        summaries.append(
            ThresholdEventSummary(
                threshold=threshold,
                count=len(selected),
                share_pct=(len(selected) / total * 100 if total else None),
                mean_5d_pct=mean_5d,
                median_5d_pct=median_5d,
                win_rate_5d_pct=win_5d,
                mean_20d_pct=mean_20d,
                median_20d_pct=median_20d,
                win_rate_20d_pct=win_20d,
            )
        )
    return summaries


def _split_returns(daily_returns: pd.Series) -> tuple[float | None, float | None]:
    if daily_returns.empty:
        return None, None
    midpoint = daily_returns.index.min() + (
        daily_returns.index.max() - daily_returns.index.min()
    ) / 2
    first = daily_returns[daily_returns.index <= midpoint]
    second = daily_returns[daily_returns.index > midpoint]
    return _total_return_pct(first), _total_return_pct(second)


def strategy_sensitivity_grid(
    stocks: list[Stock],
    histories: dict[str, pd.DataFrame],
    observations_by_code: dict[str, list[SignalObservation]],
    config: BacktestConfig,
    signal_config: SignalConfig,
    entry_thresholds: tuple[int, ...] = DEFAULT_ENTRY_THRESHOLDS,
    exit_thresholds: tuple[int, ...] = DEFAULT_EXIT_THRESHOLDS,
) -> list[StrategySensitivity]:
    """入口・出口しきい値の全組み合わせでストラテジーを再計算する。

    histories はバックテスト用に整形・補正済みの日足を渡してください。
    """
    grid: list[StrategySensitivity] = []

    for entry in entry_thresholds:
        for exit_threshold in exit_thresholds:
            if exit_threshold >= entry:
                continue
            strategy_results = []
            for stock in stocks:
                modified_observations = []
                for obs in observations_by_code.get(stock.code, []):
                    score = adjusted_score(
                        obs,
                        buy_score=signal_config.buy_score,
                        hold_score=entry,
                        caution_score=exit_threshold,
                        large_move_pct=signal_config.large_move_pct,
                    )
                    if score >= entry:
                        action = "hold"
                    elif score <= exit_threshold:
                        action = "caution"
                    else:
                        action = "neutral"
                    modified_observations.append(
                        replace(obs, action=action, score=score)
                    )
                strategy_results.append(
                    simulate_strategy(
                        stock,
                        histories.get(stock.code, pd.DataFrame()),
                        modified_observations,
                        config=config,
                        already_cleaned=True,
                    )
                )

            portfolio = portfolio_result(strategy_results)
            if portfolio is None:
                continue
            first_half, second_half = _split_returns(portfolio.daily_returns)
            grid.append(
                StrategySensitivity(
                    entry_threshold=entry,
                    exit_threshold=exit_threshold,
                    total_return_pct=portfolio.total_return_pct,
                    cagr_pct=portfolio.cagr_pct,
                    max_drawdown_pct=portfolio.max_drawdown_pct,
                    sharpe=portfolio.sharpe,
                    exposure_pct=portfolio.exposure_pct,
                    trades=portfolio.trades,
                    first_half_return_pct=first_half,
                    second_half_return_pct=second_half,
                )
            )

    _add_neighbor_sharpe(grid, entry_thresholds, exit_thresholds)
    return grid


def _add_neighbor_sharpe(
    grid: list[StrategySensitivity],
    entry_thresholds: tuple[int, ...],
    exit_thresholds: tuple[int, ...],
) -> None:
    """自分と上下左右の組み合わせの平均シャープレシオを求める。"""
    by_pair = {
        (item.entry_threshold, item.exit_threshold): item for item in grid
    }
    entry_index = {value: index for index, value in enumerate(entry_thresholds)}
    exit_index = {value: index for index, value in enumerate(exit_thresholds)}

    for item in grid:
        values: list[float] = []
        positions = [
            (entry_index[item.entry_threshold], exit_index[item.exit_threshold]),
            (entry_index[item.entry_threshold] - 1, exit_index[item.exit_threshold]),
            (entry_index[item.entry_threshold] + 1, exit_index[item.exit_threshold]),
            (entry_index[item.entry_threshold], exit_index[item.exit_threshold] - 1),
            (entry_index[item.entry_threshold], exit_index[item.exit_threshold] + 1),
        ]
        for entry_pos, exit_pos in positions:
            if not (0 <= entry_pos < len(entry_thresholds)):
                continue
            if not (0 <= exit_pos < len(exit_thresholds)):
                continue
            neighbor = by_pair.get(
                (entry_thresholds[entry_pos], exit_thresholds[exit_pos])
            )
            if neighbor is not None and neighbor.sharpe is not None:
                values.append(neighbor.sharpe)
        item.neighbor_sharpe = (
            float(pd.Series(values).mean()) if values else None
        )


def run_sensitivity(
    stocks: list[Stock],
    histories: dict[str, pd.DataFrame],
    config: BacktestConfig | None = None,
    signal_config: SignalConfig | None = None,
) -> SensitivityResult:
    """取得済みデータから感度分析全体を実行する。"""
    config = config or BacktestConfig()
    signal_config = signal_config or SignalConfig()
    # 感度分析では5日後・20日後リターンを必ず使う
    config = replace(
        config, horizons=tuple(sorted(set(config.horizons) | {5, 20}))
    )

    cleaned_histories: dict[str, pd.DataFrame] = {}
    observations_by_code: dict[str, list[SignalObservation]] = {}
    observations: list[SignalObservation] = []
    data_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp, int]] = {}
    data_quality_notes: dict[str, list[str]] = {}

    for stock in stocks:
        df, notes = _clean_history_with_notes(histories.get(stock.code))
        cleaned_histories[stock.code] = df
        if notes:
            data_quality_notes[stock.code] = notes
        if not df.empty:
            data_ranges[stock.code] = (
                _normalized_date(df.index.min()),
                _normalized_date(df.index.max()),
                len(df),
            )
        stock_observations = generate_observations(
            stock, df, config=config, signal_config=signal_config
        )
        observations_by_code[stock.code] = stock_observations
        observations.extend(stock_observations)

    return SensitivityResult(
        config=config,
        signal_config=signal_config,
        observations=observations,
        score_buckets=summarize_score_buckets(observations),
        buy_thresholds=summarize_threshold_events(
            observations, DEFAULT_BUY_THRESHOLDS, "buy", signal_config
        ),
        sell_thresholds=summarize_threshold_events(
            observations, DEFAULT_SELL_THRESHOLDS, "sell", signal_config
        ),
        strategy_grid=strategy_sensitivity_grid(
            stocks,
            cleaned_histories,
            observations_by_code,
            config,
            signal_config,
        ),
        data_ranges=data_ranges,
        data_quality_notes=data_quality_notes,
    )


def _threshold_table(
    summaries: list[ThresholdEventSummary], current_threshold: int
) -> list[str]:
    lines = [
        "| しきい値 | 件数 | 割合 | 5日後平均 | 5日後中央値 | 5日後勝率 | "
        "20日後平均 | 20日後中央値 | 20日後勝率 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        mark = " ←現在" if summary.threshold == current_threshold else ""
        lines.append(
            f"| {summary.threshold:+d}{mark} | {summary.count:,} | "
            f"{_fmt_pct(summary.share_pct, decimals=1, signed=False)} | "
            f"{_fmt_pct(summary.mean_5d_pct)} | "
            f"{_fmt_pct(summary.median_5d_pct)} | "
            f"{_fmt_pct(summary.win_rate_5d_pct, decimals=1, signed=False)} | "
            f"{_fmt_pct(summary.mean_20d_pct)} | "
            f"{_fmt_pct(summary.median_20d_pct)} | "
            f"{_fmt_pct(summary.win_rate_20d_pct, decimals=1, signed=False)} |"
        )
    return lines


def _strategy_row(item: StrategySensitivity, current: bool = False) -> str:
    mark = " ←現在" if current else ""
    return (
        f"| {item.entry_threshold:+d} | {item.exit_threshold:+d}{mark} | "
        f"{_fmt_pct(item.total_return_pct, decimals=1)} | "
        f"{_fmt_pct(item.cagr_pct, decimals=1)} | "
        f"{_fmt_pct(item.max_drawdown_pct, decimals=1)} | "
        f"{_fmt_number(item.sharpe)} | "
        f"{_fmt_number(item.neighbor_sharpe)} | "
        f"{_fmt_pct(item.exposure_pct, decimals=1, signed=False)} | "
        f"{item.trades:,} | "
        f"{_fmt_pct(item.first_half_return_pct, decimals=1)} | "
        f"{_fmt_pct(item.second_half_return_pct, decimals=1)} |"
    )


def _strategy_table(items: list[StrategySensitivity], result: SensitivityResult) -> list[str]:
    lines = [
        "| 入口 | 出口 | 総リターン | 年率 | 最大DD | シャープ | 近傍平均シャープ | "
        "保有率 | 売買回数 | 前半 | 後半 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in items:
        current = (
            item.entry_threshold == result.signal_config.hold_score
            and item.exit_threshold == result.signal_config.caution_score
        )
        lines.append(_strategy_row(item, current=current))
    return lines


def _heatmap(
    grid: list[StrategySensitivity], metric: str, percent: bool
) -> list[str]:
    by_pair = {
        (item.entry_threshold, item.exit_threshold): item for item in grid
    }
    lines = [
        "| 入口＼出口 | "
        + " | ".join(f"{value:+d}" for value in DEFAULT_EXIT_THRESHOLDS)
        + " |",
        "|---:|" + "---:|" * len(DEFAULT_EXIT_THRESHOLDS),
    ]
    for entry in DEFAULT_ENTRY_THRESHOLDS:
        cells = []
        for exit_threshold in DEFAULT_EXIT_THRESHOLDS:
            item = by_pair.get((entry, exit_threshold))
            value = getattr(item, metric) if item is not None else None
            cells.append(
                _fmt_pct(value, decimals=0)
                if percent
                else _fmt_number(value)
            )
        lines.append(f"| {entry:+d} | " + " | ".join(cells) + " |")
    return lines


def build_markdown(result: SensitivityResult, stocks: list[Stock]) -> str:
    """感度分析結果をMarkdownにまとめる。"""
    config = result.config
    signal_config = result.signal_config
    lines: list[str] = []
    lines.append("# 🌙 Project 月 売買シグナル しきい値感度分析")
    lines.append("")
    lines.append(
        f"取得期間: {config.period}／売買コスト: 1回あたり"
        f"{config.transaction_cost_bps:.0f}bps／現在のしきい値: "
        f"買い{signal_config.buy_score:+d}、入口（保有）{signal_config.hold_score:+d}、"
        f"出口（注意）{signal_config.caution_score:+d}、売却{signal_config.sell_score:+d}"
    )
    lines.append("")
    lines.append("## 前提")
    lines.append("")
    lines.append("- 各日の素スコアは、その日までのデータだけで計算しています（先読みなし）。")
    lines.append("- 売買は翌営業日の始値、ストラテジーは全銘柄平均（日次リバランス）です。")
    lines.append(
        "- 買い・売却しきい値はラベルの強さだけを変えます。"
        "ストラテジーに効くのは入口（hold_score）と出口（caution_score）です。"
    )
    lines.append(
        "- 過去の適時開示は使わないため、開示直後の買い候補保留は再現していません。"
    )
    lines.append(
        "- 最も良い組み合わせを探すのではなく、近くのしきい値でも結果が安定する"
        "範囲があるかを見るための分析です。"
    )
    lines.append("")

    lines.append("## データ範囲")
    lines.append("")
    lines.append("| 銘柄 | 開始 | 終了 | 日足本数 |")
    lines.append("|---|---|---|---:|")
    for stock in stocks:
        data_range = result.data_ranges.get(stock.code)
        if data_range is None:
            lines.append(f"| {stock.name}（{stock.code}） | 取得失敗 | ― | 0 |")
        else:
            start, end, count = data_range
            lines.append(
                f"| {stock.name}（{stock.code}） | {_date_text(start)} | "
                f"{_date_text(end)} | {count:,} |"
            )
    lines.append("")
    if result.data_quality_notes:
        lines.append("データ品質の補正:")
        stock_by_code = {stock.code: stock for stock in stocks}
        for code, notes in result.data_quality_notes.items():
            stock = stock_by_code.get(code)
            label = f"{stock.name}（{code}）" if stock else code
            for note in notes:
                lines.append(f"- {label}: {note}")
        lines.append("")

    lines.append("## スコア帯ごとの将来リターン")
    lines.append("")
    lines.append("| スコア | 件数 | 5日後平均 | 5日後中央値 | 20日後平均 | 20日後中央値 | 20日後勝率 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for bucket in result.score_buckets:
        lines.append(
            f"| {bucket.label} | {bucket.count:,} | "
            f"{_fmt_pct(bucket.mean_5d_pct)} | {_fmt_pct(bucket.median_5d_pct)} | "
            f"{_fmt_pct(bucket.mean_20d_pct)} | "
            f"{_fmt_pct(bucket.median_20d_pct)} | "
            f"{_fmt_pct(bucket.win_rate_20d_pct, decimals=1, signed=False)} |"
        )
    lines.append("")

    lines.append("## 買い候補しきい値の感度")
    lines.append("")
    lines.append("スコアがしきい値以上だった観測だけを集計しています。")
    lines.append("")
    lines.extend(_threshold_table(result.buy_thresholds, signal_config.buy_score))
    lines.append("")

    lines.append("## 売却検討しきい値の感度")
    lines.append("")
    lines.append("スコアがしきい値以下だった観測だけを集計しています。")
    lines.append("")
    lines.extend(_threshold_table(result.sell_thresholds, signal_config.sell_score))
    lines.append("")

    current_items = [
        item
        for item in result.strategy_grid
        if item.entry_threshold == signal_config.hold_score
        and item.exit_threshold == signal_config.caution_score
    ]
    entry_varied = [
        item
        for item in result.strategy_grid
        if item.exit_threshold == signal_config.caution_score
    ]
    exit_varied = [
        item
        for item in result.strategy_grid
        if item.entry_threshold == signal_config.hold_score
    ]

    lines.append("## 入口しきい値だけを変えた場合")
    lines.append("")
    lines.append(f"出口は現在の{signal_config.caution_score:+d}に固定しています。")
    lines.append("")
    lines.extend(_strategy_table(entry_varied, result))
    lines.append("")

    lines.append("## 出口しきい値だけを変えた場合")
    lines.append("")
    lines.append(f"入口は現在の{signal_config.hold_score:+d}に固定しています。")
    lines.append("")
    lines.extend(_strategy_table(exit_varied, result))
    lines.append("")

    lines.append("## 入口×出口 総リターン")
    lines.append("")
    lines.extend(_heatmap(result.strategy_grid, "total_return_pct", percent=True))
    lines.append("")

    lines.append("## 入口×出口 シャープレシオ")
    lines.append("")
    lines.extend(_heatmap(result.strategy_grid, "sharpe", percent=False))
    lines.append("")

    lines.append("## 入口×出口 最大ドローダウン")
    lines.append("")
    lines.extend(_heatmap(result.strategy_grid, "max_drawdown_pct", percent=True))
    lines.append("")

    top_neighbor = sorted(
        result.strategy_grid,
        key=lambda item: (
            item.neighbor_sharpe is not None,
            item.neighbor_sharpe or -999,
        ),
        reverse=True,
    )[:10]
    top_return = sorted(
        result.strategy_grid,
        key=lambda item: (
            item.total_return_pct is not None,
            item.total_return_pct or -999,
        ),
        reverse=True,
    )[:10]

    lines.append("## 近傍平均シャープが高い組み合わせ（上位10）")
    lines.append("")
    lines.append(
        "自分と上下左右のしきい値の平均です。単独のピークより、"
        "安定した範囲を見るための指標です。"
    )
    lines.append("")
    lines.extend(_strategy_table(top_neighbor, result))
    lines.append("")

    lines.append("## 総リターンが高い組み合わせ（上位10）")
    lines.append("")
    lines.append("過去データ内での順位であり、将来の成績を示すものではありません。")
    lines.append("")
    lines.extend(_strategy_table(top_return, result))
    lines.append("")

    if current_items:
        lines.append("## 現在の組み合わせ")
        lines.append("")
        lines.extend(_strategy_table(current_items, result))
        lines.append("")

    lines.append("## 全組み合わせ")
    lines.append("")
    lines.extend(_strategy_table(result.strategy_grid, result))
    lines.append("")

    lines.append("## 読み方と限界")
    lines.append("")
    lines.append(
        "- しきい値を少し変えただけで結果が大きく変わる場合は、"
        "その組み合わせは偶然に左右されている可能性があります。"
    )
    lines.append(
        "- 前半と後半の両方で大きく崩れず、近傍平均シャープも高い範囲は、"
        "単独の最良値より信頼しやすい候補です。"
    )
    lines.append(
        "- 現在の監視銘柄だけで検証しているため銘柄選択の偏りがあります。"
        "この結果だけでしきい値を最適化すると過剰適合になります。"
    )
    lines.append(
        "- 無料データの誤り、売買コストの仮定、税金・為替・流動性により、"
        "実際の結果とは異なります。"
    )
    return "\n".join(lines) + "\n"


def collect_and_build(
    config: BacktestConfig | None = None,
    signal_config: SignalConfig | None = None,
) -> tuple[str, SensitivityResult, list[Stock]]:
    """データを取得して感度分析結果のMarkdownを作る。"""
    from concurrent.futures import ThreadPoolExecutor

    config = config or load_backtest_config()
    signal_config = signal_config or load_signal_config()
    stocks = load_watchlist()
    codes = tuple(stock.code for stock in stocks)
    if codes:
        with ThreadPoolExecutor(max_workers=min(len(codes), 8)) as executor:
            histories = dict(
                zip(
                    codes,
                    executor.map(
                        lambda code: fetch_history(
                            code, period=config.period, auto_adjust=True
                        ),
                        codes,
                    ),
                )
            )
    else:
        histories = {}
    result = run_sensitivity(
        stocks, histories, config=config, signal_config=signal_config
    )
    return build_markdown(result, stocks), result, stocks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Project 月 売買シグナルのしきい値感度分析を実行します"
    )
    parser.add_argument("--period", help="取得期間（例: 2y, 5y, 10y, max）")
    parser.add_argument(
        "--cost-bps", type=float, help="売買1回あたりの想定コスト（bps）"
    )
    parser.add_argument("--output", help="結果Markdownの保存先（省略時は表示のみ）")
    args = parser.parse_args(argv)

    config = load_backtest_config()
    if args.period:
        config.period = args.period
    if args.cost_bps is not None:
        config.transaction_cost_bps = max(args.cost_bps, 0.0)

    text, _, _ = collect_and_build(config=config)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"感度分析結果を保存しました: {args.output}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
