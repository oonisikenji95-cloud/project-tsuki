
import streamlit as st

st.set_page_config(
    page_title="Project Tsuki",
    page_icon="🌙",
    layout="wide"
)

st.title("🌙 Project Tsuki")
st.subheader("株式投資・分析ダッシュボード")

st.info("Project Tsuki の開発を開始しました。")

st.header("監視銘柄")

stocks = {
    "ノースサンド": "446A",
    "さくらインターネット": "3778",
    "ソフトバンク": "9434",
    "高砂熱学工業": "1969",
    "八洲電機": "3153",
    "セグエグループ": "3968",
}

for name, code in stocks.items():
    st.write(f"**{name}**（{code}）")

st.caption("Project Tsuki - 初期開発版")
