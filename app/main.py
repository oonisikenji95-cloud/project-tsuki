"""Project 月 ダッシュボード（第5段階）。

朝に前日のまとめを見るための画面です。
出来高急増・大きな値動き・移動平均線の抜け・直近の適時開示を警告として表示し、
日足指標から売買シグナル（参考判定、発注なし）と、そのバックテストを表示します。
実戦部門・スカウト部門ごとに、監視銘柄の終値・前日比・出来高を一覧表示します。
銘柄を選ぶと日足チャート（終値＋移動平均、出来高）を表示します。
あわせて、銘柄ごとのニュースと適時開示（TDnet）の見出しも表示します。

起動方法:
    streamlit run app/main.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# app/data.py を読み込めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

from alerts import Alert, evaluate_all_alerts, load_alert_config
from backtest import (
    build_markdown as build_backtest_markdown,
)
from backtest import load_backtest_config, run_backtest
from data import DEPARTMENTS, Stock, add_moving_averages, fetch_history, load_watchlist, summarize
from news import NewsItem, fetch_all_news, fetch_disclosures
from sensitivity import (
    build_markdown as build_sensitivity_markdown,
)
from sensitivity import run_sensitivity
from signals import Signal, evaluate_all_signals, load_signal_config

RECENT_DAYS = 3  # この日数以内のニュース・開示に「新着」印を付ける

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


@st.cache_data(ttl=3600, show_spinner=False)
def get_backtest_histories(
    codes: tuple[str, ...], period: str
) -> dict[str, pd.DataFrame]:
    """バックテスト用の調整済み日足を並行取得する（1時間キャッシュ）。"""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(len(codes), 8)) as executor:
        results = executor.map(
            lambda code: fetch_history(code, period=period, auto_adjust=True), codes
        )
    return dict(zip(codes, results))


@st.cache_data(ttl=3600, show_spinner=False)
def get_all_news(codes: tuple[str, ...]) -> dict[str, list[NewsItem] | None]:
    """全銘柄のニュースを取得する（1時間キャッシュ）。"""
    return fetch_all_news(codes, limit=10)


@st.cache_data(ttl=3600, show_spinner=False)
def get_disclosures(codes: tuple[str, ...]) -> dict[str, list[NewsItem]] | None:
    """全銘柄の適時開示を1リクエストで取得する（1時間キャッシュ）。"""
    # 全銘柄合計の上限なので、銘柄数が増えても各銘柄分が残るよう多めに取る
    return fetch_disclosures(codes, limit=300)


def format_number(value, decimals=0):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "―"
    return f"{value:,.{decimals}f}"


def format_signed(value, decimals=0, suffix=""):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "―"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:,.{decimals}f}{suffix}"


def build_table(
    stocks: list[Stock],
    histories: dict[str, pd.DataFrame],
    alert_codes: set[str] | None = None,
) -> pd.DataFrame:
    """部門ごとの一覧表を作る。取得できなかった銘柄も行として残す。"""
    alert_codes = alert_codes or set()
    rows = []
    for stock in stocks:
        summary = summarize(histories.get(stock.code, pd.DataFrame()))
        name = f"⚠️ {stock.name}" if stock.code in alert_codes else stock.name
        if summary is None:
            rows.append(
                {
                    "銘柄名": name,
                    "コード": stock.code,
                    "終値": "取得できませんでした",
                    "前日比": "―",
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
                "銘柄名": name,
                "コード": stock.code,
                "終値": stock.format_price(summary["close"]),
                "前日比": stock.format_change(summary["change"]),
                "前日比（%）": format_signed(summary["change_pct"], decimals=2, suffix="%"),
                "出来高（株）": format_number(summary["volume"]),
                "出来高 前日比（%）": format_signed(
                    summary["volume_change_pct"], decimals=1, suffix="%"
                ),
                "日付": date_text,
            }
        )
    return pd.DataFrame(rows)


def show_alerts_section(alerts: list[Alert]) -> None:
    """警告欄を表示する（警告がある銘柄を目立たせる）。"""
    st.header("⚠️ 警告")
    st.caption(
        "出来高急増・大きな値動き・移動平均線の上抜け／下抜け・直近の適時開示を"
        "自動判定しています。しきい値は config/alerts.yaml で変更できます。"
    )
    if not alerts:
        st.success("警告はありませんでした。")
        return
    for alert in alerts:
        dept = DEPARTMENTS.get(alert.department, alert.department)
        st.warning(f"**{alert.name}（{alert.code}／{dept}）**: {alert.message}")


def show_signals_section(signals: list[Signal]) -> None:
    """売買シグナル（参考判定）を表示する。発注機能ではない。"""
    st.header("🧭 売買シグナル（参考）")
    st.caption(
        "日足のトレンド・モメンタム・出来高などを点数化した機械的な参考判定です。"
        "発注は行いません。スコアは-100〜100で、正が強い、負が弱い状態を示します。"
        "しきい値は config/signals.yaml で変更できます。"
    )
    if not signals:
        st.info("判定できる銘柄がありませんでした。")
        return

    rows = []
    for signal in signals:
        dept = DEPARTMENTS.get(signal.department, signal.department)
        rows.append(
            {
                "銘柄": f"{signal.icon} {signal.name}（{signal.code}／{dept}）",
                "判定": signal.label,
                "スコア": f"{signal.score:+d}",
                "一致度": signal.agreement_label,
                "主な根拠": "／".join(signal.reasons[:3]) or "根拠なし",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("判定根拠の詳細"):
        for signal in signals:
            st.markdown(
                f"**{signal.icon} {signal.name}（{signal.code}）: "
                f"{signal.label}（{signal.score:+d}）**"
            )
            for reason in signal.reasons:
                st.markdown(f"- {reason}")


def show_backtest_section(stocks: list[Stock]) -> None:
    """売買シグナルのバックテストを、ボタン操作で実行して表示する。"""
    st.header("🧪 売買シグナル バックテスト")
    config = load_backtest_config()
    st.caption(
        f"過去{config.period}の調整済み日足で、各日のシグナルを先読みなしで再計算します。"
        "売買は翌営業日の始値、売買コストは1回あたり"
        f"{config.transaction_cost_bps:.0f}bpsを想定します。"
        "計算に少し時間がかかるため、ボタンを押したときだけ実行します。"
    )
    codes = tuple(stock.code for stock in stocks)
    backtest_col, sensitivity_col = st.columns(2)
    with backtest_col:
        run_backtest_clicked = st.button("バックテストを実行")
    with sensitivity_col:
        run_sensitivity_clicked = st.button("しきい値感度を調べる")

    if run_backtest_clicked:
        with st.spinner("バックテストを実行しています…"):
            histories = get_backtest_histories(codes, config.period)
            result = run_backtest(
                stocks,
                histories,
                config=config,
                signal_config=load_signal_config(),
            )
            st.session_state["backtest_markdown"] = build_backtest_markdown(
                result, stocks
            )

    if run_sensitivity_clicked:
        with st.spinner("しきい値感度を調べています…"):
            histories = get_backtest_histories(codes, config.period)
            result = run_sensitivity(
                stocks,
                histories,
                config=config,
                signal_config=load_signal_config(),
            )
            st.session_state["sensitivity_markdown"] = (
                build_sensitivity_markdown(result, stocks)
            )

    markdown = st.session_state.get("backtest_markdown")
    if markdown:
        st.markdown(markdown)
    else:
        st.info("まだ実行していません。コマンドでは `python -m app.backtest` でも実行できます。")

    sensitivity_markdown = st.session_state.get("sensitivity_markdown")
    if sensitivity_markdown:
        st.markdown(sensitivity_markdown)
    else:
        st.info(
            "感度分析はまだ実行していません。"
            "コマンドでは `python -m app.sensitivity` でも実行できます。"
        )


def show_chart(stock: Stock, df: pd.DataFrame) -> None:
    """選択銘柄の日足チャート（終値＋移動平均、出来高）を表示する。"""
    st.subheader(f"{stock.name}（{stock.code}）日足チャート")

    if df is None or df.empty:
        st.warning("この銘柄のデータを取得できませんでした。時間をおいて再度お試しください。")
        return

    chart_df = add_moving_averages(df)
    # 日付だけのインデックスにして見やすくする
    chart_df.index = pd.to_datetime(chart_df.index).tz_localize(None)

    st.caption(f"終値と移動平均（25日・75日）／単位: {stock.currency_label}")
    st.line_chart(chart_df[["Close", "MA25", "MA75"]])

    if "Volume" in chart_df.columns:
        st.caption("出来高")
        st.bar_chart(chart_df[["Volume"]])


def format_news_line(item: NewsItem) -> str:
    """ニュース1件をMarkdown行にする（新着には印を付ける）。"""
    mark = "🆕 " if item.is_recent(days=RECENT_DAYS) else ""
    date_text = (
        item.published_at.strftime("%Y-%m-%d %H:%M") if item.published_at else "日時不明"
    )
    title = item.title.replace("[", "［").replace("]", "］")
    return f"- {mark}{date_text} [{title}]({item.url})（{item.source}）"


def show_news_section(
    stocks: list[Stock],
    news_by_code: dict[str, list[NewsItem] | None],
    disclosures_by_code: dict[str, list[NewsItem]] | None,
) -> None:
    """銘柄ごとのニュース・適時開示を表示する。"""
    st.header("ニュース・適時開示")
    st.caption(
        f"🆕 は直近{RECENT_DAYS}日以内の新着です。"
        "ニュースは Yahoo Finance、適時開示は TDnet（やのしんWEB-API経由）から取得しています。"
        "リンク先の内容は未検証のため、公式情報で確認してください。"
    )

    for department, label in DEPARTMENTS.items():
        dept_stocks = [s for s in stocks if s.department == department]
        st.subheader(label)
        if not dept_stocks:
            st.write("銘柄が登録されていません。")
            continue
        for stock in dept_stocks:
            disclosures = (
                disclosures_by_code.get(stock.code, [])
                if disclosures_by_code is not None
                else None
            )
            news = news_by_code.get(stock.code)
            recent_count = sum(
                1
                for item in (disclosures or []) + (news or [])
                if item.is_recent(days=RECENT_DAYS)
            )
            header = f"{stock.name}（{stock.code}）"
            if recent_count:
                header += f"　🆕 新着{recent_count}件"
            with st.expander(header, expanded=recent_count > 0):
                st.markdown("**適時開示（TDnet）**")
                if not stock.is_japanese:
                    st.write("米国株のため、TDnet適時開示の対象外です。")
                elif disclosures is None:
                    st.write("取得できませんでした。時間をおいて再度お試しください。")
                elif not disclosures:
                    st.write("直近の適時開示はありませんでした。")
                else:
                    for item in disclosures[:5]:
                        st.markdown(format_news_line(item))

                st.markdown("**ニュース**")
                if news is None:
                    st.write("取得できませんでした。時間をおいて再度お試しください。")
                elif not news:
                    st.write("直近のニュースはありませんでした。")
                else:
                    for item in news[:5]:
                        st.markdown(format_news_line(item))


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

    codes = tuple(stock.code for stock in stocks)
    with st.spinner("ニュース・適時開示を取得しています…"):
        news_by_code = get_all_news(codes)
        disclosures_by_code = get_disclosures(codes)

    alerts = evaluate_all_alerts(
        stocks,
        histories,
        disclosures_by_code=disclosures_by_code,
        config=load_alert_config(),
    )
    show_alerts_section(alerts)
    alert_codes = {a.code for a in alerts}

    signals = evaluate_all_signals(
        stocks,
        histories,
        disclosures_by_code=disclosures_by_code,
        config=load_signal_config(),
    )
    show_signals_section(signals)

    for department, label in DEPARTMENTS.items():
        dept_stocks = [s for s in stocks if s.department == department]
        st.header(label)
        if not dept_stocks:
            st.info("銘柄が登録されていません。config/watchlist.yaml で追加できます。")
            continue
        st.dataframe(
            build_table(dept_stocks, histories, alert_codes=alert_codes),
            width='stretch',
            hide_index=True,
        )

    st.header("チャート")
    labels = [f"{s.name}（{s.code}）" for s in stocks]
    selected_label = st.selectbox("銘柄を選んでください", labels)
    selected = stocks[labels.index(selected_label)]
    show_chart(selected, histories.get(selected.code, pd.DataFrame()))

    show_news_section(stocks, news_by_code, disclosures_by_code)

    show_backtest_section(stocks)

    st.caption(
        "Project Tsuki - 第5段階（前日まとめ＋ニュース・適時開示＋警告＋"
        "売買シグナル＋バックテスト）"
    )


if __name__ == "__main__":
    main()
