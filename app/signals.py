"""Project 月 売買シグナル判定モジュール（第4段階）。

日足データから、トレンド・モメンタム・出来高などを点数化し、
「買い候補／保有継続寄り／様子見／注意／売却検討」の参考判定を出します。

重要:
- これは発注機能ではありません。楽天証券への注文は一切行いません。
- 判定はテクニカル指標に基づく機械的な参考情報で、将来の値動きや
  利益を保証するものではありません。
- 適時開示は内容の良し悪しを自動判定できないため、点数には入れず
  「内容確認が必要」として根拠欄に表示します。安全装置として、開示直後は
  買い候補判定を保留し、開示と急落が重なった場合は注意以下に制限します。
- 無料データに基づくため、遅延・欠落・誤りを含む場合があります。

しきい値は config/signals.yaml で変更できます。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

JST = timezone(timedelta(hours=9))

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SIGNALS_PATH = ROOT_DIR / "config" / "signals.yaml"


@dataclass
class SignalConfig:
    """シグナル判定のしきい値。"""

    buy_score: int = 35
    hold_score: int = 10
    caution_score: int = -10
    sell_score: int = -35
    ma_short_days: int = 25
    ma_long_days: int = 75
    rsi_period: int = 14
    rsi_overbought: float = 75.0
    rsi_oversold: float = 30.0
    volume_average_days: int = 20
    volume_surge_ratio: float = 1.5
    breakout_days: int = 20
    drawdown_days: int = 60
    drawdown_warn_pct: float = 15.0
    large_move_pct: float = 5.0
    disclosure_recent_days: int = 3


@dataclass
class Signal:
    """1銘柄分の売買シグナル（参考判定）。"""

    code: str
    name: str
    department: str
    action: str  # buy / hold / neutral / caution / sell / insufficient
    label: str
    score: int  # -100〜100。正が強い、負が弱い
    agreement_label: str  # 指標の一致度: 高 / 中 / 低
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def icon(self) -> str:
        return {
            "buy": "🟢",
            "hold": "🔵",
            "neutral": "⚪",
            "caution": "🟡",
            "sell": "🔴",
            "insufficient": "⚫",
        }.get(self.action, "⚪")


def load_signal_config(path: Path | str = DEFAULT_SIGNALS_PATH) -> SignalConfig:
    """設定ファイルからしきい値を読み込む。無い・壊れている場合は既定値。"""
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception:
        return SignalConfig()
    if not isinstance(raw, dict):
        return SignalConfig()

    config = SignalConfig()
    for key in SignalConfig.__dataclass_fields__:
        if key in raw and raw[key] is not None:
            try:
                value = type(getattr(config, key))(raw[key])
            except (TypeError, ValueError):
                continue
            setattr(config, key, value)

    # 判定境界の大小関係が壊れている設定は使わず、既定値に戻す
    if not (
        config.buy_score > config.hold_score > config.caution_score > config.sell_score
    ):
        defaults = SignalConfig()
        config.buy_score = defaults.buy_score
        config.hold_score = defaults.hold_score
        config.caution_score = defaults.caution_score
        config.sell_score = defaults.sell_score
    return config


def _label_for(action: str, department: str) -> str:
    if action == "buy":
        return "買い増し候補" if department == "jissen" else "買い候補"
    if action == "hold":
        return "保有継続寄り" if department == "jissen" else "監視継続寄り"
    if action == "sell":
        return "売却検討" if department == "jissen" else "見送り検討"
    return {
        "neutral": "様子見",
        "caution": "注意",
        "insufficient": "データ不足",
    }.get(action, "様子見")


def _action_for_score(score: int, config: SignalConfig) -> str:
    if score >= config.buy_score:
        return "buy"
    if score >= config.hold_score:
        return "hold"
    if score > config.caution_score:
        return "neutral"
    if score > config.sell_score:
        return "caution"
    return "sell"


def _return_pct(closes: pd.Series, days: int) -> float | None:
    if len(closes) <= days:
        return None
    base = float(closes.iloc[-(days + 1)])
    if base == 0:
        return None
    return (float(closes.iloc[-1]) - base) / base * 100


def _rsi(closes: pd.Series, period: int) -> float | None:
    if len(closes) <= period:
        return None
    delta = closes.diff().dropna()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
    avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
    if pd.isna(avg_gain) or pd.isna(avg_loss):
        return None
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = float(avg_gain) / float(avg_loss)
    return 100 - (100 / (1 + rs))


def _macd_histogram(closes: pd.Series) -> tuple[float, float] | None:
    if len(closes) < 35:
        return None
    ema_fast = closes.ewm(span=12, adjust=False).mean()
    ema_slow = closes.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    return float(histogram.iloc[-1]), float(histogram.iloc[-2])


def _is_recent(published_at, days: int, now: datetime) -> bool:
    if published_at is None:
        return False
    return now - timedelta(days=days) <= published_at <= now + timedelta(days=1)


def evaluate_signal(
    stock,
    df: pd.DataFrame | None,
    disclosures: list | None = None,
    config: SignalConfig | None = None,
    now: datetime | None = None,
) -> Signal:
    """1銘柄分の売買シグナルを判定する（純粋関数、発注はしない）。"""
    config = config or SignalConfig()
    now = now or datetime.now(JST)

    def insufficient(reason: str) -> Signal:
        return Signal(
            code=stock.code,
            name=stock.name,
            department=stock.department,
            action="insufficient",
            label=_label_for("insufficient", stock.department),
            score=0,
            agreement_label="低",
            reasons=[reason],
            metrics={},
        )

    if df is None or df.empty or "Close" not in df.columns:
        return insufficient("株価データを取得できていないため判定できません")

    closes = df["Close"].dropna()
    ma_short_days = max(int(config.ma_short_days), 2)
    if len(closes) < ma_short_days:
        return insufficient(
            f"日足データが{len(closes)}日分しかなく、"
            f"{ma_short_days}日移動平均を計算できないため判定を保留します"
        )

    close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])
    change_pct = (close - prev_close) / prev_close * 100 if prev_close else 0.0

    scored_reasons: list[tuple[int, str]] = []
    safety_notes: list[str] = []
    notes: list[str] = []
    metrics: dict = {"close": close, "change_pct": change_pct}

    def add(points: int, reason: str) -> None:
        scored_reasons.append((points, reason))

    # --- トレンド: 終値と短期移動平均 ---
    ma_short = closes.rolling(window=ma_short_days).mean()
    ma_short_latest = float(ma_short.iloc[-1])
    metrics[f"ma{ma_short_days}"] = ma_short_latest
    if close > ma_short_latest:
        add(12, f"終値が{ma_short_days}日移動平均線より上")
    elif close < ma_short_latest:
        add(-12, f"終値が{ma_short_days}日移動平均線より下")

    # 移動平均線の抜けは、単なる位置より変化として重視する
    ma_short_prev = float(ma_short.iloc[-2])
    if prev_close <= ma_short_prev and close > ma_short_latest:
        add(4, f"{ma_short_days}日移動平均線を上抜け")
    elif prev_close >= ma_short_prev and close < ma_short_latest:
        add(-4, f"{ma_short_days}日移動平均線を下抜け")

    # --- トレンド: 短期・長期移動平均の位置関係 ---
    ma_long_days = max(int(config.ma_long_days), ma_short_days + 1)
    if len(closes) >= ma_long_days:
        ma_long = closes.rolling(window=ma_long_days).mean()
        ma_long_latest = float(ma_long.iloc[-1])
        metrics[f"ma{ma_long_days}"] = ma_long_latest
        if ma_short_latest > ma_long_latest:
            add(12, f"{ma_short_days}日線が{ma_long_days}日線より上（上昇トレンド寄り）")
        elif ma_short_latest < ma_long_latest:
            add(-12, f"{ma_short_days}日線が{ma_long_days}日線より下（下降トレンド寄り）")

    # --- トレンド: 短期移動平均の傾き ---
    if len(ma_short.dropna()) >= 6:
        ma_5days_ago = float(ma_short.iloc[-6])
        if ma_5days_ago:
            slope_pct = (ma_short_latest - ma_5days_ago) / ma_5days_ago * 100
            metrics["ma_slope_5d_pct"] = slope_pct
            if slope_pct >= 1.0:
                add(6, f"{ma_short_days}日線が5日間で{slope_pct:+.1f}%と上向き")
            elif slope_pct <= -1.0:
                add(-6, f"{ma_short_days}日線が5日間で{slope_pct:+.1f}%と下向き")

    # --- モメンタム: 5日・20日リターン ---
    return_5d = _return_pct(closes, 5)
    if return_5d is not None:
        metrics["return_5d_pct"] = return_5d
        if return_5d >= 5:
            add(6, f"直近5日で{return_5d:+.1f}%")
        elif return_5d <= -5:
            add(-6, f"直近5日で{return_5d:+.1f}%")

    return_20d = _return_pct(closes, 20)
    if return_20d is not None:
        metrics["return_20d_pct"] = return_20d
        if return_20d >= 10:
            add(8, f"直近20日で{return_20d:+.1f}%")
        elif return_20d >= 3:
            add(4, f"直近20日で{return_20d:+.1f}%")
        elif return_20d <= -10:
            add(-8, f"直近20日で{return_20d:+.1f}%")
        elif return_20d <= -3:
            add(-4, f"直近20日で{return_20d:+.1f}%")

    # --- RSI: 勢いと過熱感 ---
    rsi = _rsi(closes, max(int(config.rsi_period), 2))
    if rsi is not None:
        metrics["rsi"] = rsi
        if rsi >= config.rsi_overbought:
            add(-8, f"RSI {rsi:.0f}で過熱感があり、追い買いは慎重に")
        elif rsi >= 55:
            add(8, f"RSI {rsi:.0f}で買い勢力が優勢")
        elif rsi >= 45:
            add(2, f"RSI {rsi:.0f}で中立圏")
        elif rsi > config.rsi_oversold:
            add(-4, f"RSI {rsi:.0f}で売り勢力が優勢")
        else:
            add(-4, f"RSI {rsi:.0f}で売られ過ぎ圏（反発と下落継続の両方に注意）")

    # --- MACDヒストグラム ---
    macd_hist = _macd_histogram(closes)
    if macd_hist is not None:
        latest_hist, prev_hist = macd_hist
        metrics["macd_histogram"] = latest_hist
        if latest_hist > 0:
            add(8, "MACDヒストグラムがプラス")
        elif latest_hist < 0:
            add(-8, "MACDヒストグラムがマイナス")
        if prev_hist <= 0 < latest_hist:
            add(4, "MACDがゴールデンクロス寄りに転換")
        elif prev_hist >= 0 > latest_hist:
            add(-4, "MACDがデッドクロス寄りに転換")

    # --- 出来高による裏付け ---
    if "Volume" in df.columns:
        volumes = df["Volume"].dropna()
        volume_days = max(int(config.volume_average_days), 1)
        if len(volumes) >= volume_days + 1:
            latest_volume = float(volumes.iloc[-1])
            average_volume = float(volumes.iloc[-(volume_days + 1) : -1].mean())
            if average_volume > 0:
                ratio = latest_volume / average_volume
                metrics["volume_ratio"] = ratio
                if ratio >= config.volume_surge_ratio and change_pct > 0:
                    add(8, f"上昇に出来高増が伴う（{volume_days}日平均の{ratio:.1f}倍）")
                elif ratio >= config.volume_surge_ratio and change_pct < 0:
                    add(-8, f"下落に出来高増が伴う（{volume_days}日平均の{ratio:.1f}倍）")

    # --- 直近高値・安値の更新 ---
    breakout_days = max(int(config.breakout_days), 2)
    if len(df) > breakout_days:
        prior = df.iloc[-(breakout_days + 1) : -1]
        prior_high = float(prior["High"].max()) if "High" in prior.columns else float(prior["Close"].max())
        prior_low = float(prior["Low"].min()) if "Low" in prior.columns else float(prior["Close"].min())
        metrics["prior_high"] = prior_high
        metrics["prior_low"] = prior_low
        if close > prior_high:
            add(12, f"直近{breakout_days}日の高値を終値で更新")
        elif close < prior_low:
            add(-12, f"直近{breakout_days}日の安値を終値で更新")

    # --- 高値からの下落率 ---
    drawdown_days = max(int(config.drawdown_days), 2)
    recent_closes = closes.tail(drawdown_days)
    recent_high = float(recent_closes.max())
    if recent_high > 0:
        drawdown_pct = (close - recent_high) / recent_high * 100
        metrics["drawdown_from_high_pct"] = drawdown_pct
        if drawdown_pct <= -max(config.drawdown_warn_pct, 0):
            add(
                -8,
                f"直近{drawdown_days}日高値から{drawdown_pct:.1f}%下落",
            )

    # --- 大きな値動き ---
    if change_pct <= -abs(config.large_move_pct):
        add(-12, f"前日比{change_pct:+.1f}%と大きく下落")
    elif change_pct >= abs(config.large_move_pct):
        add(3, f"前日比{change_pct:+.1f}%と大きく上昇（急騰後の追い買いは慎重に）")

    recent_disclosures = [
        item
        for item in disclosures or []
        if _is_recent(
            getattr(item, "published_at", None),
            config.disclosure_recent_days,
            now,
        )
    ]

    score = max(-100, min(100, sum(points for points, _ in scored_reasons)))
    # 安全装置を適用する前の素スコア。しきい値の感度分析で使う
    metrics["raw_score"] = score

    # --- イベント直後の安全装置 ---
    # 決算などで急落した直後は、過去の上昇トレンドが残っていても
    # 「買い増し候補」とは判定しない。開示内容を確認するまでは慎重側に倒す。
    large_move = abs(config.large_move_pct)
    if change_pct <= -large_move and recent_disclosures:
        if score > config.caution_score:
            score = config.caution_score
            safety_notes.append(
                "適時開示と急落が重なっているため、内容確認まで判定を注意以下に制限"
            )
    elif change_pct <= -large_move:
        if score > config.hold_score - 1:
            score = config.hold_score - 1
            safety_notes.append("急落直後のため、買い判定を保留して様子見以下に制限")
    elif recent_disclosures and score >= config.buy_score:
        score = config.buy_score - 1
        safety_notes.append("適時開示の内容確認まで、買い候補判定を保留")
    elif change_pct >= large_move + 3 and score >= config.buy_score:
        score = config.buy_score - 1
        safety_notes.append("急騰直後の追い買いを避けるため、買い候補判定を保留")

    metrics["safety_cap_applied"] = bool(safety_notes)
    action = _action_for_score(score, config)

    positive_points = sum(points for points, _ in scored_reasons if points > 0)
    negative_points = -sum(points for points, _ in scored_reasons if points < 0)
    total_points = positive_points + negative_points
    agreement = (
        max(positive_points, negative_points) / total_points if total_points else 0.0
    )
    if len(closes) >= ma_long_days and agreement >= 0.65:
        agreement_label = "高"
    elif len(closes) >= 40:
        agreement_label = "中"
    else:
        agreement_label = "低"

    # 影響の大きい根拠から並べる
    reasons = [
        reason
        for _, reason in sorted(
            scored_reasons, key=lambda item: abs(item[0]), reverse=True
        )
    ]

    if recent_disclosures:
        notes.append(
            f"直近{config.disclosure_recent_days}日以内に適時開示{len(recent_disclosures)}件"
            "（内容確認が必要なため点数には含めていません）"
        )

    if "インバース" in stock.name:
        notes.append(
            "インバース型のため、この判定が強いほど日経平均は弱い局面を示します"
        )

    if "ブル2倍" in stock.name or "レバレッジ" in stock.name:
        notes.append(
            "日経平均の日次変動率の2倍を目指すレバレッジ型ETFのため、"
            "長期では日経平均の2倍の値動きにはなりません"
        )

    return Signal(
        code=stock.code,
        name=stock.name,
        department=stock.department,
        action=action,
        label=_label_for(action, stock.department),
        score=score,
        agreement_label=agreement_label,
        reasons=safety_notes + reasons + notes,
        metrics=metrics,
    )


def evaluate_all_signals(
    stocks: list,
    histories: dict[str, pd.DataFrame],
    disclosures_by_code: dict[str, list] | None = None,
    config: SignalConfig | None = None,
    now: datetime | None = None,
) -> list[Signal]:
    """全銘柄分の売買シグナルをまとめて判定する（発注はしない）。"""
    signals: list[Signal] = []
    for stock in stocks:
        disclosures = None
        if disclosures_by_code is not None:
            disclosures = disclosures_by_code.get(stock.code, [])
        signals.append(
            evaluate_signal(
                stock,
                histories.get(stock.code),
                disclosures=disclosures,
                config=config,
                now=now,
            )
        )
    return signals
