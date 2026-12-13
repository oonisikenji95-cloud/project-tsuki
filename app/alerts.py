"""Project 月 警告判定モジュール（第3段階）。

朝のまとめで「気になる動き」を拾うための判定です。判定は純粋関数で、
データ取得は行いません（取得済みの日足データと適時開示を渡してください）。

警告の種類:
- volume_surge : 出来高急増（最新日が直近平均の一定倍以上）
- price_move   : 株価の大きな変動（前日比が一定%以上）
- ma_cross_up  : 終値が移動平均線を上抜け
- ma_cross_down: 終値が移動平均線を下抜け
- disclosure   : 直近の適時開示

しきい値は config/alerts.yaml で変更できます。
無料データに基づく判定のため、誤りを含む場合があります。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

JST = timezone(timedelta(hours=9))

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ALERTS_PATH = ROOT_DIR / "config" / "alerts.yaml"


@dataclass
class AlertConfig:
    """警告のしきい値。"""

    volume_surge_ratio: float = 2.0
    volume_average_days: int = 20
    price_change_pct: float = 5.0
    ma_days: int = 25
    disclosure_recent_days: int = 3


@dataclass
class Alert:
    """警告1件。"""

    code: str
    name: str
    department: str
    kind: str  # volume_surge / price_move / ma_cross_up / ma_cross_down / disclosure
    message: str
    # 判定に使った数値など（表示・テスト用）
    details: dict = field(default_factory=dict)


def load_alert_config(path: Path | str = DEFAULT_ALERTS_PATH) -> AlertConfig:
    """設定ファイルからしきい値を読み込む。無い・壊れている場合は既定値。"""
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception:
        return AlertConfig()
    if not isinstance(raw, dict):
        return AlertConfig()

    config = AlertConfig()
    for key in (
        "volume_surge_ratio",
        "volume_average_days",
        "price_change_pct",
        "ma_days",
        "disclosure_recent_days",
    ):
        if key in raw and raw[key] is not None:
            try:
                value = type(getattr(config, key))(raw[key])
            except (TypeError, ValueError):
                continue
            setattr(config, key, value)
    return config


def _is_recent(published_at, days: int, now: datetime) -> bool:
    if published_at is None:
        return False
    return now - timedelta(days=days) <= published_at <= now + timedelta(days=1)


def evaluate_alerts(
    stock,
    df: pd.DataFrame | None,
    disclosures: list | None = None,
    config: AlertConfig | None = None,
    now: datetime | None = None,
) -> list[Alert]:
    """1銘柄分の警告を判定する（純粋関数）。

    stock は name / code / department 属性を持つオブジェクト（data.Stock）。
    df は日足データ（Close / Volume 列、インデックスは日付）。
    disclosures は NewsItem のリスト（None は取得失敗で、開示判定をしない）。
    """
    config = config or AlertConfig()
    now = now or datetime.now(JST)
    alerts: list[Alert] = []

    def add(kind: str, message: str, details: dict | None = None) -> None:
        alerts.append(
            Alert(
                code=stock.code,
                name=stock.name,
                department=stock.department,
                kind=kind,
                message=message,
                details=details or {},
            )
        )

    if df is not None and not df.empty and "Close" in df.columns:
        closes = df["Close"].dropna()

        # --- 株価の大きな変動 ---
        if len(closes) >= 2:
            close = float(closes.iloc[-1])
            prev_close = float(closes.iloc[-2])
            if prev_close != 0:
                change_pct = (close - prev_close) / prev_close * 100
                if abs(change_pct) >= config.price_change_pct:
                    direction = "上昇" if change_pct > 0 else "下落"
                    add(
                        "price_move",
                        f"株価が前日比 {change_pct:+.2f}% と大きく{direction}しています"
                        f"（終値 {stock.format_price(close)}）",
                        {"close": close, "change_pct": change_pct},
                    )

        # --- 出来高急増 ---
        if "Volume" in df.columns:
            volumes = df["Volume"].dropna()
            days = max(int(config.volume_average_days), 1)
            # 最新日を除いた直近 days 日の平均と比べる
            if len(volumes) >= days + 1:
                latest_volume = float(volumes.iloc[-1])
                average_volume = float(volumes.iloc[-(days + 1) : -1].mean())
                if average_volume > 0:
                    ratio = latest_volume / average_volume
                    if ratio >= config.volume_surge_ratio:
                        add(
                            "volume_surge",
                            f"出来高が急増しています（直近{days}日平均の {ratio:.1f}倍、"
                            f"{latest_volume:,.0f}株）",
                            {
                                "volume": latest_volume,
                                "average_volume": average_volume,
                                "ratio": ratio,
                            },
                        )

        # --- 移動平均線の上抜け／下抜け ---
        ma_days = max(int(config.ma_days), 1)
        if len(closes) >= ma_days + 1:
            ma = closes.rolling(window=ma_days).mean()
            close = float(closes.iloc[-1])
            prev_close = float(closes.iloc[-2])
            ma_latest = float(ma.iloc[-1])
            ma_prev = float(ma.iloc[-2])
            if prev_close <= ma_prev and close > ma_latest:
                add(
                    "ma_cross_up",
                    f"終値が{ma_days}日移動平均線を上抜けしました"
                    f"（終値 {stock.format_price(close)} / MA{ma_days} {stock.format_price(ma_latest)}）",
                    {"close": close, "ma": ma_latest},
                )
            elif prev_close >= ma_prev and close < ma_latest:
                add(
                    "ma_cross_down",
                    f"終値が{ma_days}日移動平均線を下抜けしました"
                    f"（終値 {stock.format_price(close)} / MA{ma_days} {stock.format_price(ma_latest)}）",
                    {"close": close, "ma": ma_latest},
                )

    # --- 直近の適時開示 ---
    for item in disclosures or []:
        if _is_recent(getattr(item, "published_at", None), config.disclosure_recent_days, now):
            date_text = item.published_at.strftime("%Y-%m-%d")
            add(
                "disclosure",
                f"直近{config.disclosure_recent_days}日以内に適時開示があります"
                f"（{date_text}「{item.title}」）",
                {"title": item.title, "url": getattr(item, "url", "")},
            )

    return alerts


def evaluate_all_alerts(
    stocks: list,
    histories: dict[str, pd.DataFrame],
    disclosures_by_code: dict[str, list] | None = None,
    config: AlertConfig | None = None,
    now: datetime | None = None,
) -> list[Alert]:
    """全銘柄分の警告をまとめて判定する。"""
    alerts: list[Alert] = []
    for stock in stocks:
        disclosures = None
        if disclosures_by_code is not None:
            disclosures = disclosures_by_code.get(stock.code, [])
        alerts.extend(
            evaluate_alerts(
                stock,
                histories.get(stock.code),
                disclosures=disclosures,
                config=config,
                now=now,
            )
        )
    return alerts
