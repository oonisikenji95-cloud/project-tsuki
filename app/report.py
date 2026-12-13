"""Project 月 毎朝のまとめ生成（第4段階）。

監視銘柄の終値・前日比・出来高、警告、売買シグナル（参考判定）、
新着の適時開示・ニュース見出しをMarkdown テキストにまとめて出力します。
売買シグナルは表示のみで、発注は行いません。

使い方（リポジトリのルートで実行）:
    python -m app.report            # まとめを表示。通知設定があれば送信もする
    python -m app.report --no-notify  # 表示のみ（送信しない）

通知は環境変数が設定されている場合のみ送ります（app/notify.py 参照）。
設定が無い場合は表示のみで正常終了します。
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# app/ 配下のモジュールを、-m 実行でも直接実行でも読み込めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from alerts import Alert, AlertConfig, evaluate_all_alerts, load_alert_config  # noqa: E402
from data import DEPARTMENTS, Stock, fetch_history, load_watchlist, summarize  # noqa: E402
from news import NewsItem, fetch_all_news, fetch_disclosures  # noqa: E402
from notify import send_notifications  # noqa: E402
from signals import (  # noqa: E402
    Signal,
    SignalConfig,
    evaluate_all_signals,
    load_signal_config,
)

JST = timezone(timedelta(hours=9))
RECENT_DAYS = 3


def _fmt_number(value, decimals=0):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "―"
    return f"{value:,.{decimals}f}"


def _fmt_signed(value, decimals=0, suffix=""):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "―"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:,.{decimals}f}{suffix}"


def _date_text(value) -> str:
    return value.strftime("%Y-%m-%d") if hasattr(value, "strftime") else str(value)


def build_report(
    stocks: list[Stock],
    histories: dict[str, pd.DataFrame],
    news_by_code: dict[str, list[NewsItem] | None] | None = None,
    disclosures_by_code: dict[str, list[NewsItem]] | None = None,
    alerts: list[Alert] | None = None,
    signals: list[Signal] | None = None,
    signal_config: SignalConfig | None = None,
    now: datetime | None = None,
) -> str:
    """取得済みデータから毎朝のまとめ（Markdown）を作る純粋関数。"""
    now = now or datetime.now(JST)
    news_by_code = news_by_code or {}
    alerts = alerts or []
    if signals is None:
        signals = evaluate_all_signals(
            stocks,
            histories,
            disclosures_by_code=disclosures_by_code,
            config=signal_config,
            now=now,
        )
    alerts_by_code: dict[str, list[Alert]] = {}
    for alert in alerts:
        alerts_by_code.setdefault(alert.code, []).append(alert)

    summaries = {s.code: summarize(histories.get(s.code, pd.DataFrame())) for s in stocks}
    dates = [s["date"] for s in summaries.values() if s is not None]
    latest = _date_text(max(dates)) if dates else "不明"

    lines: list[str] = []
    lines.append(f"# 🌙 Project 月 朝のまとめ（{now.strftime('%Y-%m-%d')}）")
    lines.append("")
    lines.append(f"表示している終値は {latest} のものです（銘柄により異なる場合があります）。")
    lines.append("")

    # --- 警告 ---
    lines.append("## ⚠️ 警告")
    if alerts:
        for alert in alerts:
            dept = DEPARTMENTS.get(alert.department, alert.department)
            lines.append(f"- **{alert.name}（{alert.code}／{dept}）**: {alert.message}")
    else:
        lines.append("- 警告はありませんでした。")
    lines.append("")

    # --- 売買シグナル（参考判定、発注はしない） ---
    lines.append("## 🧭 売買シグナル（参考）")
    lines.append("")
    lines.append(
        "日足のトレンド・モメンタム・出来高などを点数化した機械的な参考判定です。"
        "発注は行いません。スコアは-100〜100で、正が強い、負が弱い状態を示します。"
    )
    lines.append("")
    if signals:
        lines.append("| 銘柄 | 判定 | スコア | 一致度 | 主な根拠 |")
        lines.append("|---|---|---:|---|---|")
        for signal in signals:
            reasons = "／".join(signal.reasons[:3]).replace("|", "｜") or "根拠なし"
            lines.append(
                f"| {signal.icon} {signal.name}（{signal.code}） "
                f"| {signal.label} | {signal.score:+d} | {signal.agreement_label} "
                f"| {reasons} |"
            )
    else:
        lines.append("判定できる銘柄がありませんでした。")
    lines.append("")

    # --- 部門ごとの一覧 ---
    for department, label in DEPARTMENTS.items():
        dept_stocks = [s for s in stocks if s.department == department]
        lines.append(f"## {label}")
        lines.append("")
        if not dept_stocks:
            lines.append("銘柄が登録されていません。")
            lines.append("")
            continue
        lines.append("| 銘柄 | 終値 | 前日比 | 出来高（株） | 日付 |")
        lines.append("|---|---:|---:|---:|---|")
        for stock in dept_stocks:
            summary = summaries.get(stock.code)
            mark = "⚠️ " if stock.code in alerts_by_code else ""
            if summary is None:
                lines.append(
                    f"| {mark}{stock.name}（{stock.code}） | 取得できませんでした | ― | ― | ― |"
                )
                continue
            change = (
                f"{stock.format_change(summary['change'])}"
                f"（{_fmt_signed(summary['change_pct'], decimals=2, suffix='%')}）"
            )
            lines.append(
                f"| {mark}{stock.name}（{stock.code}） "
                f"| {stock.format_price(summary['close'])} "
                f"| {change} "
                f"| {_fmt_number(summary['volume'])} "
                f"| {_date_text(summary['date'])} |"
            )
        lines.append("")

    # --- 新着の開示・ニュース ---
    lines.append(f"## 🆕 直近{RECENT_DAYS}日の適時開示・ニュース")
    found = False
    if disclosures_by_code is None:
        lines.append("- 適時開示を取得できませんでした。")
        found = True
    for stock in stocks:
        disclosures = (
            disclosures_by_code.get(stock.code, [])
            if disclosures_by_code is not None
            else []
        )
        news = news_by_code.get(stock.code)
        if news is None and stock.code in news_by_code:
            lines.append(f"- {stock.name}（{stock.code}）: ニュースを取得できませんでした")
            found = True
        recent = [
            item
            for item in (disclosures or []) + (news or [])
            if item.is_recent(days=RECENT_DAYS, now=now)
        ]
        for item in recent:
            found = True
            kind = "適時開示" if item.kind == "disclosure" else "ニュース"
            date_text = (
                item.published_at.strftime("%Y-%m-%d %H:%M")
                if item.published_at
                else "日時不明"
            )
            title = item.title.replace("[", "［").replace("]", "］")
            lines.append(
                f"- {stock.name}（{stock.code}）[{kind}] {date_text} "
                f"[{title}]({item.url})（{item.source}）"
            )
    if not found:
        lines.append("- 新着はありませんでした。")
    lines.append("")
    lines.append(
        "※ 無料データ（Yahoo Finance／やのしんTDnet WEB-API）のため、遅延・欠落・誤りを"
        "含む場合があります。売買シグナルは将来の値動きを保証するものではありません。"
        "重要な開示は公式サイトで確認し、投資判断は自己責任で行ってください。"
    )
    return "\n".join(lines) + "\n"


def collect_and_build(
    config: AlertConfig | None = None,
    signal_config: SignalConfig | None = None,
    now: datetime | None = None,
) -> str:
    """データを取得してまとめを作る（ネットワークを使う）。"""
    from concurrent.futures import ThreadPoolExecutor

    stocks = load_watchlist()
    config = config or load_alert_config()
    signal_config = signal_config or load_signal_config()
    codes = tuple(s.code for s in stocks)

    if codes:
        with ThreadPoolExecutor(max_workers=min(len(codes), 8)) as executor:
            histories = dict(
                zip(codes, executor.map(lambda c: fetch_history(c, period="6mo"), codes))
            )
    else:
        histories = {}
    news_by_code = fetch_all_news(codes, limit=10)
    disclosures_by_code = fetch_disclosures(codes, limit=300)
    alerts = evaluate_all_alerts(
        stocks, histories, disclosures_by_code=disclosures_by_code, config=config, now=now
    )
    signals = evaluate_all_signals(
        stocks,
        histories,
        disclosures_by_code=disclosures_by_code,
        config=signal_config,
        now=now,
    )
    return build_report(
        stocks,
        histories,
        news_by_code=news_by_code,
        disclosures_by_code=disclosures_by_code,
        alerts=alerts,
        signals=signals,
        now=now,
    )


def load_env_file(path: Path | None = None) -> None:
    """リポジトリ直下の .env があれば読み込む（既存の環境変数は上書きしない）。"""
    path = path or (Path(__file__).resolve().parent.parent / ".env")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project 月 毎朝のまとめを生成します")
    parser.add_argument(
        "--no-notify",
        action="store_true",
        help="通知を送らず、表示のみにする（既定は、環境変数の設定がある場合のみ送信）",
    )
    args = parser.parse_args(argv)

    load_env_file()
    text = collect_and_build()
    print(text)

    if not args.no_notify:
        results = send_notifications(text)
        for result in results:
            if result.ok:
                print(f"[通知] {result.channel} へ送信しました。", file=sys.stderr)
            else:
                print(
                    f"[通知] {result.channel} への送信に失敗しました: {result.detail}",
                    file=sys.stderr,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
