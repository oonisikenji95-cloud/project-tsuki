"""Project 月 売買シグナル バックテスト（第5段階）。

過去の日足データで各日のシグナルを再計算し、次の2つを検証します。

1. イベントスタディ:
   シグナル翌営業日の始値で入った場合、1日後・5日後・20日後の終値までの
   リターンを判定別に集計します。
2. 簡易ストラテジー:
   「買い候補／保有継続寄り」で保有、「注意／売却検討」で現金化、
   「様子見」は直前の状態を維持するルールを、翌営業日の始値で売買した
   前提でシミュレーションします。売買コストも差し引きます。

先読み防止のため、ある日のシグナル判定にはその日までのデータだけを使い、
売買は翌営業日の始値で行う前提にしています。

注意:
- これは発注機能ではありません。
- 過去の適時開示データは使わないため、現在の運用にある
  「開示直後は買い候補を保留する」安全装置は再現していません。
  急落直後の制限は価格データだけで再現します。
- 現在の監視銘柄で検証するため、銘柄選択の偏り（生存者バイアス）があります。
- 無料の調整済み価格を使うため、遅延・欠落・誤りを含む場合があります。
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

# app/ 配下のモジュールを、-m 実行でも直接実行でも読み込めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import Stock, fetch_history, load_watchlist  # noqa: E402
from signals import SignalConfig, evaluate_signal, load_signal_config  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BACKTEST_PATH = ROOT_DIR / "config" / "backtest.yaml"

ACTION_ORDER = ["buy", "hold", "neutral", "caution", "sell"]
ACTION_LABELS = {
    "buy": "買い候補／買い増し候補",
    "hold": "保有継続寄り",
    "neutral": "様子見",
    "caution": "注意",
    "sell": "売却／見送り検討",
    "insufficient": "データ不足",
}
LONG_ACTIONS = {"buy", "hold"}
EXIT_ACTIONS = {"caution", "sell"}


@dataclass
class BacktestConfig:
    """バックテストの前提条件。"""

    period: str = "5y"
    warmup_days: int = 80
    horizons: tuple[int, ...] = (1, 5, 20)
    transaction_cost_bps: float = 10.0


@dataclass
class SignalObservation:
    """過去のある日のシグナルと、その後のリターン。"""

    code: str
    name: str
    department: str
    date: pd.Timestamp
    action: str
    label: str
    score: int
    forward_returns: dict[int, float] = field(default_factory=dict)
    raw_score: int | None = None
    change_pct: float | None = None


@dataclass
class EventSummary:
    """判定別・保有期間別の将来リターン集計。"""

    action: str
    label: str
    horizon: int
    count: int
    mean_pct: float | None
    median_pct: float | None
    win_rate_pct: float | None
    std_pct: float | None


@dataclass
class StrategyResult:
    """簡易ストラテジーと買い持ちの比較結果。"""

    code: str
    name: str
    department: str
    start_date: pd.Timestamp | None
    end_date: pd.Timestamp | None
    trading_days: int
    total_return_pct: float | None
    buy_hold_return_pct: float | None
    cagr_pct: float | None
    buy_hold_cagr_pct: float | None
    max_drawdown_pct: float | None
    buy_hold_max_drawdown_pct: float | None
    sharpe: float | None
    buy_hold_sharpe: float | None
    exposure_pct: float | None
    invested_win_rate_pct: float | None
    trades: int
    daily_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    buy_hold_daily_returns: pd.Series = field(
        default_factory=lambda: pd.Series(dtype=float)
    )


@dataclass
class BacktestResult:
    """バックテスト全体の結果。"""

    config: BacktestConfig
    observations: list[SignalObservation]
    event_summaries: list[EventSummary]
    strategy_results: list[StrategyResult]
    portfolio_result: StrategyResult | None
    correlations: dict[int, float | None]
    data_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp, int]]
    data_quality_notes: dict[str, list[str]] = field(default_factory=dict)


def load_backtest_config(
    path: Path | str = DEFAULT_BACKTEST_PATH,
) -> BacktestConfig:
    """設定ファイルから前提条件を読み込む。無い・壊れている場合は既定値。"""
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception:
        return BacktestConfig()
    if not isinstance(raw, dict):
        return BacktestConfig()

    config = BacktestConfig()
    if raw.get("period"):
        config.period = str(raw["period"])
    try:
        config.warmup_days = max(int(raw.get("warmup_days", config.warmup_days)), 25)
    except (TypeError, ValueError):
        pass
    horizons = raw.get("horizons")
    if isinstance(horizons, list):
        parsed = []
        for horizon in horizons:
            try:
                value = int(horizon)
            except (TypeError, ValueError):
                continue
            if value > 0 and value not in parsed:
                parsed.append(value)
        if parsed:
            config.horizons = tuple(sorted(parsed))
    try:
        config.transaction_cost_bps = max(
            float(raw.get("transaction_cost_bps", config.transaction_cost_bps)), 0.0
        )
    except (TypeError, ValueError):
        pass
    return config


_SPLIT_FACTORS = (2, 3, 4, 5, 10, 20, 25, 50, 100)


def _nearest_split_factor(value: float) -> int:
    return min(_SPLIT_FACTORS, key=lambda factor: abs(value - factor) / factor)


def _scale_prices(
    df: pd.DataFrame, rows: slice, price_factor: float, volume_factor: float
) -> None:
    for column in ["Open", "High", "Low", "Close"]:
        if column in df.columns:
            df.iloc[rows, df.columns.get_loc(column)] *= price_factor
    if "Volume" in df.columns:
        df.iloc[rows, df.columns.get_loc("Volume")] *= volume_factor


def _repair_price_scale_anomalies(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """分割未調整などによる明らかな価格スケールの段差を補正する。

    無料データでは、株式分割前の価格が調整されず、終値が突然100分の1に
    なったり、1日だけ100分の1で記録されたりする場合があります。
    そのまま計算すると-99%や+9,000%といった架空のリターンになるため、
    分割倍率に近い段差だけを検出して価格と出来高のスケールをそろえます。
    """
    result = df.copy()
    notes: list[str] = []
    if len(result) < 3:
        return result, notes

    # 1日だけ価格スケールがずれている行を補正する
    for index in range(1, len(result) - 1):
        prev_close = float(result["Close"].iloc[index - 1])
        close = float(result["Close"].iloc[index])
        next_close = float(result["Close"].iloc[index + 1])
        if min(prev_close, close, next_close) <= 0:
            continue
        ratio = close / prev_close
        next_ratio = next_close / close
        if ratio < 0.2 and next_ratio > 5 and 0.5 <= ratio * next_ratio <= 2:
            factor = _nearest_split_factor(1 / ratio)
            _scale_prices(result, slice(index, index + 1), factor, 1 / factor)
            notes.append(
                f"{_normalized_date(result.index[index]).strftime('%Y-%m-%d')}の"
                f"価格が1日だけ約1/{factor}で記録されていたため補正"
            )
        elif ratio > 5 and next_ratio < 0.2 and 0.5 <= ratio * next_ratio <= 2:
            factor = _nearest_split_factor(ratio)
            _scale_prices(result, slice(index, index + 1), 1 / factor, factor)
            notes.append(
                f"{_normalized_date(result.index[index]).strftime('%Y-%m-%d')}の"
                f"価格が1日だけ約{factor}倍で記録されていたため補正"
            )

    # 分割前の価格が未調整で、価格スケールが恒常的に変わっている場合を補正する
    for index in range(1, len(result)):
        prev_close = float(result["Close"].iloc[index - 1])
        close = float(result["Close"].iloc[index])
        if min(prev_close, close) <= 0:
            continue
        ratio = close / prev_close
        if 0.34 <= ratio <= 3:
            continue

        following = result["Close"].iloc[index : index + 5].astype(float)
        following_ratio = float(following.median()) / prev_close
        if ratio < 1:
            factor = _nearest_split_factor(1 / ratio)
            expected_ratio = 1 / factor
            if abs(ratio - expected_ratio) / expected_ratio > 0.35:
                continue
            if following_ratio >= 0.5:
                continue
            if "Volume" in result.columns:
                prior_volume = result["Volume"].iloc[max(0, index - 5) : index]
                following_volume = result["Volume"].iloc[index : index + 5]
                if float(prior_volume.median()) > 0:
                    volume_ratio = float(following_volume.median()) / float(
                        prior_volume.median()
                    )
                    if not (factor / 3 <= volume_ratio <= factor * 3):
                        continue
            _scale_prices(result, slice(0, index), 1 / factor, factor)
            notes.append(
                f"{_normalized_date(result.index[index]).strftime('%Y-%m-%d')}前後の"
                f"約1/{factor}の価格段差を分割未調整とみなし、分割前価格を補正"
            )
        else:
            factor = _nearest_split_factor(ratio)
            if abs(ratio - factor) / factor > 0.35:
                continue
            if following_ratio <= 2:
                continue
            if "Volume" in result.columns:
                prior_volume = result["Volume"].iloc[max(0, index - 5) : index]
                following_volume = result["Volume"].iloc[index : index + 5]
                if float(prior_volume.median()) > 0:
                    volume_ratio = float(following_volume.median()) / float(
                        prior_volume.median()
                    )
                    if not (1 / (factor * 3) <= volume_ratio <= 3 / factor):
                        continue
            _scale_prices(result, slice(0, index), factor, 1 / factor)
            notes.append(
                f"{_normalized_date(result.index[index]).strftime('%Y-%m-%d')}前後の"
                f"約{factor}倍の価格段差を株式併合未調整とみなし、併合前価格を補正"
            )

    return result, notes


def _clean_history_with_notes(
    df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, list[str]]:
    """バックテストに必要な列だけを残し、日付順に整えて段差を補正する。"""
    if df is None or df.empty:
        return pd.DataFrame(), []
    columns = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if "Open" not in columns or "Close" not in columns:
        return pd.DataFrame(), []
    result = df[columns].copy()
    result = result.dropna(subset=["Open", "Close"])
    result = result[(result["Open"] > 0) & (result["Close"] > 0)]
    result = result.sort_index()
    # 同じ日付が重複していたら最後の行を残す
    result = result[~result.index.duplicated(keep="last")]
    return _repair_price_scale_anomalies(result)


def _clean_history(df: pd.DataFrame | None) -> pd.DataFrame:
    """バックテスト用に整えた日足データを返す。"""
    cleaned, _ = _clean_history_with_notes(df)
    return cleaned


def _normalized_date(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp.normalize()


def generate_observations(
    stock: Stock,
    df: pd.DataFrame,
    config: BacktestConfig | None = None,
    signal_config: SignalConfig | None = None,
) -> list[SignalObservation]:
    """各日のシグナルと将来リターンを計算する。

    シグナル判定には判定日までのデータだけを渡すため、先読みはしません。
    将来リターンは「翌営業日の始値で入り、保有期間後の終値で出る」
    前提の粗リターン（売買コスト控除前）です。
    """
    config = config or BacktestConfig()
    signal_config = signal_config or SignalConfig()
    df = _clean_history(df)
    observations: list[SignalObservation] = []
    if len(df) <= config.warmup_days:
        return observations

    opens = df["Open"].astype(float)
    closes = df["Close"].astype(float)

    # 最終日は翌営業日の始値が無いため、シグナル日として扱わない
    for index in range(config.warmup_days - 1, len(df) - 1):
        signal = evaluate_signal(
            stock,
            df.iloc[: index + 1],
            disclosures=[],
            config=signal_config,
        )
        if signal.action == "insufficient":
            continue

        entry_price = float(opens.iloc[index + 1])
        forward_returns: dict[int, float] = {}
        for horizon in config.horizons:
            exit_index = index + horizon
            if exit_index < len(df) and entry_price > 0:
                exit_price = float(closes.iloc[exit_index])
                forward_returns[horizon] = (exit_price / entry_price - 1) * 100

        observations.append(
            SignalObservation(
                code=stock.code,
                name=stock.name,
                department=stock.department,
                date=_normalized_date(df.index[index]),
                action=signal.action,
                label=signal.label,
                score=signal.score,
                forward_returns=forward_returns,
                raw_score=getattr(signal, "metrics", {}).get(
                    "raw_score", signal.score
                ),
                change_pct=getattr(signal, "metrics", {}).get("change_pct"),
            )
        )
    return observations


def summarize_events(
    observations: list[SignalObservation],
    horizons: tuple[int, ...] = (1, 5, 20),
) -> list[EventSummary]:
    """判定別・保有期間別に将来リターンを集計する。"""
    summaries: list[EventSummary] = []
    for horizon in horizons:
        for action in ACTION_ORDER:
            returns = [
                obs.forward_returns[horizon]
                for obs in observations
                if obs.action == action and horizon in obs.forward_returns
            ]
            if not returns:
                summaries.append(
                    EventSummary(
                        action=action,
                        label=ACTION_LABELS[action],
                        horizon=horizon,
                        count=0,
                        mean_pct=None,
                        median_pct=None,
                        win_rate_pct=None,
                        std_pct=None,
                    )
                )
                continue
            series = pd.Series(returns, dtype=float)
            summaries.append(
                EventSummary(
                    action=action,
                    label=ACTION_LABELS[action],
                    horizon=horizon,
                    count=len(series),
                    mean_pct=float(series.mean()),
                    median_pct=float(series.median()),
                    win_rate_pct=float((series > 0).mean() * 100),
                    std_pct=float(series.std(ddof=1)) if len(series) > 1 else 0.0,
                )
            )
    return summaries


def score_correlations(
    observations: list[SignalObservation],
    horizons: tuple[int, ...] = (1, 5, 20),
) -> dict[int, float | None]:
    """スコアと将来リターンの相関係数（ピアソン）を計算する。"""
    correlations: dict[int, float | None] = {}
    for horizon in horizons:
        pairs = [
            (obs.score, obs.forward_returns[horizon])
            for obs in observations
            if horizon in obs.forward_returns
        ]
        if len(pairs) < 3:
            correlations[horizon] = None
            continue
        frame = pd.DataFrame(pairs, columns=["score", "return_pct"])
        if frame["score"].std(ddof=0) == 0 or frame["return_pct"].std(ddof=0) == 0:
            correlations[horizon] = None
        else:
            correlations[horizon] = float(frame["score"].corr(frame["return_pct"]))
    return correlations


def _max_drawdown_pct(daily_returns: pd.Series) -> float | None:
    if daily_returns.empty:
        return None
    equity = (1 + daily_returns).cumprod()
    equity = pd.concat([pd.Series([1.0]), equity], ignore_index=True)
    drawdown = equity / equity.cummax() - 1
    return float(drawdown.min() * 100)


def _sharpe(daily_returns: pd.Series) -> float | None:
    if len(daily_returns) < 2:
        return None
    std = float(daily_returns.std(ddof=1))
    if std == 0 or math.isnan(std):
        return None
    return float(daily_returns.mean() / std * math.sqrt(252))


def _total_return_pct(daily_returns: pd.Series) -> float | None:
    if daily_returns.empty:
        return None
    return float(((1 + daily_returns).prod() - 1) * 100)


def _cagr_pct(
    total_return_pct: float | None,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
) -> float | None:
    if total_return_pct is None or start_date is None or end_date is None:
        return None
    days = (end_date - start_date).days
    if days < 30:
        return None
    years = days / 365.25
    growth = 1 + total_return_pct / 100
    if growth <= 0:
        return -100.0
    return float((growth ** (1 / years) - 1) * 100)


def _strategy_metrics(
    code: str,
    name: str,
    department: str,
    daily_returns: pd.Series,
    buy_hold_daily_returns: pd.Series,
    exposure_pct: float | None,
    invested_win_rate_pct: float | None,
    trades: int,
) -> StrategyResult:
    start_date = daily_returns.index.min() if not daily_returns.empty else None
    end_date = daily_returns.index.max() if not daily_returns.empty else None
    total_return = _total_return_pct(daily_returns)
    buy_hold_return = _total_return_pct(buy_hold_daily_returns)
    return StrategyResult(
        code=code,
        name=name,
        department=department,
        start_date=start_date,
        end_date=end_date,
        trading_days=len(daily_returns),
        total_return_pct=total_return,
        buy_hold_return_pct=buy_hold_return,
        cagr_pct=_cagr_pct(total_return, start_date, end_date),
        buy_hold_cagr_pct=_cagr_pct(buy_hold_return, start_date, end_date),
        max_drawdown_pct=_max_drawdown_pct(daily_returns),
        buy_hold_max_drawdown_pct=_max_drawdown_pct(buy_hold_daily_returns),
        sharpe=_sharpe(daily_returns),
        buy_hold_sharpe=_sharpe(buy_hold_daily_returns),
        exposure_pct=exposure_pct,
        invested_win_rate_pct=invested_win_rate_pct,
        trades=trades,
        daily_returns=daily_returns,
        buy_hold_daily_returns=buy_hold_daily_returns,
    )


def simulate_strategy(
    stock: Stock,
    df: pd.DataFrame,
    observations: list[SignalObservation],
    config: BacktestConfig | None = None,
    already_cleaned: bool = False,
) -> StrategyResult:
    """シグナルに従う簡易ストラテジーをシミュレーションする。

    - 買い候補／保有継続寄り: 翌営業日の始値から保有
    - 注意／売却検討: 翌営業日の始値で現金化
    - 様子見: 直前の保有・現金状態を維持
    - 保有期間のリターンは始値から翌営業日の始値まで
    - 保有状態が変わるたびに売買コストを差し引く
    """
    config = config or BacktestConfig()
    if not already_cleaned:
        df = _clean_history(df)
    if len(df) <= config.warmup_days or not observations:
        return _strategy_metrics(
            stock.code,
            stock.name,
            stock.department,
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            None,
            None,
            0,
        )

    dates = [_normalized_date(value) for value in df.index]
    date_to_index = {date: index for index, date in enumerate(dates)}
    action_by_index = {
        date_to_index[obs.date]: obs.action
        for obs in observations
        if obs.date in date_to_index
    }
    opens = df["Open"].astype(float)
    cost_rate = config.transaction_cost_bps / 10000

    position = 0  # 0=現金、1=保有
    trades = 0
    invested_days = 0
    invested_wins = 0
    strategy_returns: dict[pd.Timestamp, float] = {}
    buy_hold_returns: dict[pd.Timestamp, float] = {}

    # シグナル日 index の翌営業日始値から、その翌営業日始値までの区間
    for signal_index in range(config.warmup_days - 1, len(df) - 2):
        action = action_by_index.get(signal_index)
        if action in LONG_ACTIONS:
            desired_position = 1
        elif action in EXIT_ACTIONS:
            desired_position = 0
        else:
            desired_position = position

        entry_index = signal_index + 1
        exit_index = signal_index + 2
        entry_price = float(opens.iloc[entry_index])
        exit_price = float(opens.iloc[exit_index])
        if entry_price <= 0:
            continue
        market_return = exit_price / entry_price - 1
        interval_date = dates[exit_index]
        buy_hold_returns[interval_date] = market_return

        trade_cost = 0.0
        if desired_position != position:
            trades += 1
            trade_cost = cost_rate
            position = desired_position

        if position:
            invested_days += 1
            gross_return = market_return
            if gross_return > 0:
                invested_wins += 1
            strategy_returns[interval_date] = (1 + gross_return) * (1 - trade_cost) - 1
        else:
            # 現金化した区間は、売却コストだけがかかる
            strategy_returns[interval_date] = -trade_cost

    daily_returns = pd.Series(strategy_returns, dtype=float).sort_index()
    buy_hold_daily_returns = pd.Series(buy_hold_returns, dtype=float).sort_index()
    exposure = (
        invested_days / len(daily_returns) * 100 if len(daily_returns) else None
    )
    invested_win_rate = (
        invested_wins / invested_days * 100 if invested_days else None
    )
    return _strategy_metrics(
        stock.code,
        stock.name,
        stock.department,
        daily_returns,
        buy_hold_daily_returns,
        exposure,
        invested_win_rate,
        trades,
    )


def portfolio_result(strategy_results: list[StrategyResult]) -> StrategyResult | None:
    """全銘柄を日次で等ウェイト平均した参考ポートフォリオを作る。"""
    usable = [result for result in strategy_results if not result.daily_returns.empty]
    if not usable:
        return None

    strategy_frame = pd.DataFrame(
        {result.code: result.daily_returns for result in usable}
    ).sort_index()
    buy_hold_frame = pd.DataFrame(
        {result.code: result.buy_hold_daily_returns for result in usable}
    ).sort_index()
    daily_returns = strategy_frame.mean(axis=1, skipna=True).dropna()
    buy_hold_daily_returns = buy_hold_frame.mean(axis=1, skipna=True).dropna()

    exposures = [
        result.exposure_pct for result in usable if result.exposure_pct is not None
    ]
    exposure = float(pd.Series(exposures).mean()) if exposures else None
    invested_win_rate = (
        float((daily_returns[daily_returns != 0] > 0).mean() * 100)
        if (daily_returns != 0).any()
        else None
    )
    return _strategy_metrics(
        code="ALL",
        name="全銘柄平均（日次リバランス）",
        department="portfolio",
        daily_returns=daily_returns,
        buy_hold_daily_returns=buy_hold_daily_returns,
        exposure_pct=exposure,
        invested_win_rate_pct=invested_win_rate,
        trades=sum(result.trades for result in usable),
    )


def run_backtest(
    stocks: list[Stock],
    histories: dict[str, pd.DataFrame],
    config: BacktestConfig | None = None,
    signal_config: SignalConfig | None = None,
) -> BacktestResult:
    """取得済みデータからバックテスト全体を実行する。"""
    config = config or BacktestConfig()
    signal_config = signal_config or SignalConfig()

    observations: list[SignalObservation] = []
    strategy_results: list[StrategyResult] = []
    data_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp, int]] = {}
    data_quality_notes: dict[str, list[str]] = {}

    for stock in stocks:
        df, notes = _clean_history_with_notes(histories.get(stock.code))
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
        observations.extend(stock_observations)
        strategy_results.append(
            simulate_strategy(stock, df, stock_observations, config=config)
        )

    return BacktestResult(
        config=config,
        observations=observations,
        event_summaries=summarize_events(observations, config.horizons),
        strategy_results=strategy_results,
        portfolio_result=portfolio_result(strategy_results),
        correlations=score_correlations(observations, config.horizons),
        data_ranges=data_ranges,
        data_quality_notes=data_quality_notes,
    )


def _fmt_pct(value: float | None, decimals: int = 2, signed: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "―"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value:,.{decimals}f}%"


def _fmt_number(value: float | None, decimals: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "―"
    return f"{value:,.{decimals}f}"


def _date_text(value: pd.Timestamp | None) -> str:
    return value.strftime("%Y-%m-%d") if value is not None else "―"


def build_markdown(result: BacktestResult, stocks: list[Stock]) -> str:
    """バックテスト結果をMarkdownにまとめる。"""
    config = result.config
    lines: list[str] = []
    lines.append("# 🌙 Project 月 売買シグナル バックテスト")
    lines.append("")
    lines.append(
        f"取得期間: {config.period}／ウォームアップ: {config.warmup_days}営業日／"
        f"売買コスト: 1回あたり{config.transaction_cost_bps:.0f}bps"
        f"（{config.transaction_cost_bps / 100:.2f}%）"
    )
    lines.append("")
    lines.append("## 前提")
    lines.append("")
    lines.append("- シグナルは判定日の終値までのデータだけで計算します（先読みなし）。")
    lines.append("- 売買は翌営業日の始値で行う前提です。")
    lines.append(
        "- 簡易ストラテジーは「買い候補／保有継続寄り」で保有、"
        "「注意／売却検討」で現金化、「様子見」は直前の状態を維持します。"
    )
    lines.append(
        "- 過去の適時開示は使わないため、開示直後の買い候補保留は再現していません。"
        "急落直後の制限は再現しています。"
    )
    lines.append("- 価格は分割・配当調整済みデータを使います。税金・為替・流動性は含みません。")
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

    lines.append("## 判定別の将来リターン（イベントスタディ）")
    lines.append("")
    lines.append(
        "翌営業日の始値で入り、保有期間後の終値で出た場合の粗リターンです"
        "（売買コスト控除前）。毎日判定するため観測期間が重なり、"
        "件数は独立した取引数ではありません。"
    )
    lines.append("")
    lines.append("| 保有期間 | 判定 | 件数 | 平均 | 中央値 | 勝率 | 標準偏差 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for summary in result.event_summaries:
        lines.append(
            f"| {summary.horizon}日 | {summary.label} | {summary.count:,} | "
            f"{_fmt_pct(summary.mean_pct)} | {_fmt_pct(summary.median_pct)} | "
            f"{_fmt_pct(summary.win_rate_pct, decimals=1, signed=False)} | "
            f"{_fmt_pct(summary.std_pct, signed=False)} |"
        )
    lines.append("")
    correlation_text = "／".join(
        f"{horizon}日後: {_fmt_number(result.correlations.get(horizon), decimals=3)}"
        for horizon in config.horizons
    )
    lines.append(f"スコアと将来リターンの相関係数: {correlation_text}")
    lines.append("")

    lines.append("## 簡易ストラテジー vs 買い持ち")
    lines.append("")
    lines.append(
        "| 銘柄 | 期間 | 戦略リターン | 買い持ち | 戦略年率 | 買い持ち年率 | "
        "最大DD（戦略） | 最大DD（買い持ち） | シャープ（戦略） | 保有率 | 売買回数 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    all_results = list(result.strategy_results)
    if result.portfolio_result is not None:
        all_results.append(result.portfolio_result)
    for strategy in all_results:
        period = (
            f"{_date_text(strategy.start_date)}〜{_date_text(strategy.end_date)}"
            if strategy.start_date is not None
            else "―"
        )
        lines.append(
            f"| {strategy.name}（{strategy.code}） | {period} | "
            f"{_fmt_pct(strategy.total_return_pct, decimals=1)} | "
            f"{_fmt_pct(strategy.buy_hold_return_pct, decimals=1)} | "
            f"{_fmt_pct(strategy.cagr_pct, decimals=1)} | "
            f"{_fmt_pct(strategy.buy_hold_cagr_pct, decimals=1)} | "
            f"{_fmt_pct(strategy.max_drawdown_pct, decimals=1)} | "
            f"{_fmt_pct(strategy.buy_hold_max_drawdown_pct, decimals=1)} | "
            f"{_fmt_number(strategy.sharpe)} | "
            f"{_fmt_pct(strategy.exposure_pct, decimals=1, signed=False)} | "
            f"{strategy.trades:,} |"
        )
    lines.append("")

    if result.portfolio_result is not None:
        portfolio = result.portfolio_result
        lines.append("## 全銘柄平均の年別リターン")
        lines.append("")
        lines.append("| 年 | 戦略 | 買い持ち |")
        lines.append("|---:|---:|---:|")
        years = sorted(
            set(portfolio.daily_returns.index.year)
            | set(portfolio.buy_hold_daily_returns.index.year)
        )
        for year in years:
            strategy_year = portfolio.daily_returns[
                portfolio.daily_returns.index.year == year
            ]
            buy_hold_year = portfolio.buy_hold_daily_returns[
                portfolio.buy_hold_daily_returns.index.year == year
            ]
            lines.append(
                f"| {year} | {_fmt_pct(_total_return_pct(strategy_year), decimals=1)} | "
                f"{_fmt_pct(_total_return_pct(buy_hold_year), decimals=1)} |"
            )
        lines.append("")

    lines.append("## 読み方と限界")
    lines.append("")
    lines.append(
        "- 「買い候補／保有継続寄り」の平均・中央値が「注意／売却検討」より高く、"
        "スコアとの相関が正なら、シグナルに一定の判別力がある可能性があります。"
    )
    lines.append(
        "- 現在の監視銘柄だけで検証しているため、銘柄選択の偏りがあります。"
        "過去に大きく上がった銘柄が含まれると、結果は良く見えやすくなります。"
    )
    lines.append(
        "- しきい値をこの結果に合わせて何度も調整すると、過去データへの"
        "過剰適合（カーブフィッティング）になります。"
    )
    lines.append(
        "- 無料データの誤り、売買コストの仮定、税金・為替・板の流動性により、"
        "実際の結果とは異なります。過去の成績は将来を保証しません。"
    )
    return "\n".join(lines) + "\n"


def collect_and_build(
    config: BacktestConfig | None = None,
    signal_config: SignalConfig | None = None,
) -> tuple[str, BacktestResult, list[Stock]]:
    """データを取得してバックテスト結果のMarkdownを作る。"""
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
    result = run_backtest(
        stocks, histories, config=config, signal_config=signal_config
    )
    return build_markdown(result, stocks), result, stocks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Project 月 売買シグナルのバックテストを実行します"
    )
    parser.add_argument("--period", help="取得期間（例: 2y, 5y, 10y, max）")
    parser.add_argument(
        "--warmup-days", type=int, help="シグナル判定開始までの日足本数"
    )
    parser.add_argument(
        "--cost-bps", type=float, help="売買1回あたりの想定コスト（bps）"
    )
    parser.add_argument(
        "--horizons", help="保有期間をカンマ区切りで指定（例: 1,5,20）"
    )
    parser.add_argument("--output", help="結果Markdownの保存先（省略時は表示のみ）")
    args = parser.parse_args(argv)

    config = load_backtest_config()
    if args.period:
        config.period = args.period
    if args.warmup_days is not None:
        config.warmup_days = max(args.warmup_days, 25)
    if args.cost_bps is not None:
        config.transaction_cost_bps = max(args.cost_bps, 0.0)
    if args.horizons:
        try:
            horizons = tuple(
                sorted(
                    {
                        int(value.strip())
                        for value in args.horizons.split(",")
                        if value.strip() and int(value.strip()) > 0
                    }
                )
            )
        except ValueError:
            parser.error("--horizons は 1,5,20 のような形式で指定してください")
        if horizons:
            config.horizons = horizons

    text, _, _ = collect_and_build(config=config)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"バックテスト結果を保存しました: {args.output}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
