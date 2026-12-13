"""Project 月 データ取得・集計モジュール。

株価データは yfinance（Yahoo Finance）から取得します。
無料データのため遅延や誤りを含む場合があります。投資判断の際は
証券会社の公式情報で必ず確認してください。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

# リポジトリルート（app/ の1つ上）
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WATCHLIST_PATH = ROOT_DIR / "config" / "watchlist.yaml"

DEPARTMENTS = {
    "jissen": "実戦部門",
    "scout": "スカウト部門",
}


# 日本株の証券コード: 数字で始まる4文字（446A / 278A のような英字入りも含む）
_JAPANESE_CODE_RE = re.compile(r"^[0-9][0-9A-Z]{3}$")


def is_japanese_code(code: str) -> bool:
    """日本株（東証）の証券コードかどうか。

    NVDA のような英字ティッカーは米国株として扱う。
    """
    return bool(_JAPANESE_CODE_RE.match(str(code).strip().upper()))


def ticker_for(code: str) -> str:
    """yfinance 用ティッカー（日本株は .T を付け、米国株はそのまま）。"""
    code = str(code).strip()
    return f"{code}.T" if is_japanese_code(code) else code


def currency_for(code: str) -> str:
    """通貨コード（日本株は JPY、米国株は USD）。"""
    return "JPY" if is_japanese_code(code) else "USD"


@dataclass
class Stock:
    """監視銘柄1件。"""

    name: str
    code: str
    department: str  # "jissen" or "scout"

    @property
    def is_japanese(self) -> bool:
        """日本株かどうか（False なら米国株）。"""
        return is_japanese_code(self.code)

    @property
    def ticker(self) -> str:
        """yfinance 用ティッカー（東証は .T を付ける）。"""
        return ticker_for(self.code)

    @property
    def currency(self) -> str:
        """通貨コード（"JPY" or "USD"）。"""
        return currency_for(self.code)

    @property
    def currency_label(self) -> str:
        """表示用の通貨単位（"円" or "ドル"）。"""
        return "円" if self.is_japanese else "ドル"

    @property
    def price_decimals(self) -> int:
        """価格表示の小数桁数（円は0桁、ドルは2桁）。"""
        return 0 if self.is_japanese else 2

    def _decimals_for(self, value) -> int:
        # ETF（1579等）のように円でも小数になる銘柄は、小数1桁まで表示する
        if self.is_japanese and float(value) % 1 != 0:
            return 1
        return self.price_decimals

    def format_price(self, value) -> str:
        """終値などを通貨単位付きで表示する（例: 2,887円 / 127.53ドル）。"""
        if value is None:
            return "―"
        return f"{value:,.{self._decimals_for(value)}f}{self.currency_label}"

    def format_change(self, value) -> str:
        """前日比（金額）を符号・通貨単位付きで表示する。"""
        if value is None:
            return "―"
        sign = "+" if value > 0 else ""
        return f"{sign}{value:,.{self._decimals_for(value)}f}{self.currency_label}"


def load_watchlist(path: Path | str = DEFAULT_WATCHLIST_PATH) -> list[Stock]:
    """設定ファイル（YAML）から監視銘柄リストを読み込む。"""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    stocks: list[Stock] = []
    for department in DEPARTMENTS:
        for entry in raw.get(department) or []:
            stocks.append(
                Stock(
                    name=str(entry["name"]),
                    code=str(entry["code"]),
                    department=department,
                )
            )
    return stocks


def fetch_history(
    code: str, period: str = "6mo", auto_adjust: bool = False
) -> pd.DataFrame:
    """日足データを取得する。

    取得できない場合は例外を投げず、空の DataFrame を返す。
    戻り値の列: Open, High, Low, Close, Volume（インデックスは日付）
    auto_adjust=True の場合は分割・配当調整済み価格を返す（バックテスト用）。
    """
    import yfinance as yf  # 起動を速くするため、使うときに読み込む

    try:
        ticker = yf.Ticker(ticker_for(code))
        df = ticker.history(period=period, interval="1d", auto_adjust=auto_adjust)
    except Exception:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    # 必要な列だけに絞り、終値が欠けている行を落とす
    columns = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[columns].dropna(subset=["Close"])
    return df


def summarize(df: pd.DataFrame) -> dict | None:
    """日足データから「前日のまとめ」1銘柄分を計算する。

    データが1行も無ければ None を返す。
    前日データが無い場合は前日比などを None にする。
    """
    if df is None or df.empty:
        return None

    latest = df.iloc[-1]
    date = df.index[-1]
    close = float(latest["Close"])
    volume = float(latest["Volume"]) if "Volume" in df.columns else None

    result = {
        "date": date,
        "close": close,
        "prev_close": None,
        "change": None,
        "change_pct": None,
        "volume": volume,
        "prev_volume": None,
        "volume_change_pct": None,
    }

    if len(df) >= 2:
        prev = df.iloc[-2]
        prev_close = float(prev["Close"])
        result["prev_close"] = prev_close
        result["change"] = close - prev_close
        if prev_close != 0:
            result["change_pct"] = (close - prev_close) / prev_close * 100

        if volume is not None and "Volume" in df.columns:
            prev_volume = float(prev["Volume"])
            result["prev_volume"] = prev_volume
            if prev_volume != 0:
                result["volume_change_pct"] = (volume - prev_volume) / prev_volume * 100

    return result


def add_moving_averages(df: pd.DataFrame, windows: tuple[int, ...] = (25, 75)) -> pd.DataFrame:
    """終値の移動平均列（MA25, MA75 など）を追加したコピーを返す。"""
    result = df.copy()
    for window in windows:
        result[f"MA{window}"] = result["Close"].rolling(window=window).mean()
    return result
