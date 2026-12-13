"""Project 月 ダッシュボード（第1段階）。

朝に前日のまとめを見るための画面です。
実戦部門・スカウト部門ごとに、監視銘柄の終値・前日比・出来高を一覧表示し、
銘柄を選ぶと日足チャート（終値＋移動平均、出来高）を表示します。

起動方法:
    streamlit run app/main.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# app/data.py を読み込めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DEPARTMENTS, Stock, add_moving_averages, fetch_history, load_watchlist, summarize

st.set_page_config(
    page_title="Project Tsuki",
    page_icon="🌙",
    layout="wide",
)


@st.cache_data(ttl=3600, show_spinner=False)
def get_all_histories(codes: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """全銘柄の日足データを並行取得する（1時間キャッシュ）。"""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(len(codes), 8)) as executor:
        results = executor.map(lambda code: fetch_history(code, period="6mo"), codes)
    return dict(zip(codes, results))


def format_number(value, decimals=0):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "―"
    return f"{value:,.{decimals}f}"


def format_signed(value, decimals=0, suffix=""):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "―"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:,.{decimals}f}{suffix}"


def build_table(stocks: list[Stock], histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """部門ごとの一覧表を作る。取得できなかった銘柄も行として残す。"""
    rows = []
    for stock in stocks:
        summary = summarize(histories.get(stock.code, pd.DataFrame()))
        if summary is None:
            rows.append(
                {
                    "銘柄名": stock.name,
                    "コード": stock.code,
                    "終値（円）": "取得できませんでした",
                    "前日比（円）": "―",
                    "前日比（%）": "―",
                    "出来高（株）": "―",
                    "出来高 前日比（%）": "―",
                    "日付": "―",
                }
            )
            continue

        date = summary["date"]
        date_text = date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date)
        rows.append(
            {
                "銘柄名": stock.name,
                "コード": stock.code,
                "終値（円）": format_number(summary["close"]),
                "前日比（円）": format_signed(summary["change"]),
                "前日比（%）": format_signed(summary["change_pct"], decimals=2, suffix="%"),
                "出来高（株）": format_number(summary["volume"]),
                "出来高 前日比（%）": format_signed(
                    summary["volume_change_pct"], decimals=1, suffix="%"
                ),
                "日付": date_text,
            }
        )
    return pd.DataFrame(rows)


def show_chart(stock: Stock, df: pd.DataFrame) -> None:
    """選択銘柄の日足チャート（終値＋移動平均、出来高）を表示する。"""
    st.subheader(f"{stock.name}（{stock.code}）日足チャート")

    if df is None or df.empty:
        st.warning("この銘柄のデータを取得できませんでした。時間をおいて再度お試しください。")
        return

    chart_df = add_moving_averages(df)
    # 日付だけのインデックスにして見やすくする
    chart_df.index = pd.to_datetime(chart_df.index).tz_localize(None)

    st.caption("終値と移動平均（25日・75日）")
    st.line_chart(chart_df[["Close", "MA25", "MA75"]])

    if "Volume" in chart_df.columns:
        st.caption("出来高")
        st.bar_chart(chart_df[["Volume"]])


def main() -> None:
    st.title("🌙 Project Tsuki")
    st.subheader("株式投資・分析ダッシュボード（前日のまとめ）")

    st.warning(
        "株価データは無料サービス（Yahoo Finance）から取得しています。"
        "遅延や誤りを含む場合があるため、投資判断の際は証券会社の公式情報で必ず確認してください。"
    )

    try:
        stocks = load_watchlist()
    except Exception as e:
        st.error(f"監視銘柄リスト（config/watchlist.yaml）を読み込めませんでした: {e}")
        return

    if not stocks:
        st.info("監視銘柄が登録されていません。config/watchlist.yaml を編集してください。")
        return

    with st.spinner("株価データを取得しています…"):
        histories = get_all_histories(tuple(stock.code for stock in stocks))

    # データの日付（取得できた銘柄の最新日）を明記する
    summaries = [summarize(histories[stock.code]) for stock in stocks]
    dates = [s["date"] for s in summaries if s is not None]
    if dates:
        latest_date = max(dates)
        date_text = (
            latest_date.strftime("%Y年%m月%d日")
            if hasattr(latest_date, "strftime")
            else str(latest_date)
        )
        st.info(f"表示している終値は {date_text} のものです（銘柄により異なる場合があります）。")

    for department, label in DEPARTMENTS.items():
        dept_stocks = [s for s in stocks if s.department == department]
        if not dept_stocks:
            continue
        st.header(label)
        st.dataframe(
            build_table(dept_stocks, histories),
            width='stretch',
            hide_index=True,
        )

    st.header("チャート")
    labels = [f"{s.name}（{s.code}）" for s in stocks]
    selected_label = st.selectbox("銘柄を選んでください", labels)
    selected = stocks[labels.index(selected_label)]
    show_chart(selected, histories.get(selected.code, pd.DataFrame()))

    st.caption("Project Tsuki - 第1段階（監視銘柄の前日まとめ）")


if __name__ == "__main__":
    main()
