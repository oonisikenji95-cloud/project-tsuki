"""app/alerts.py の単体テスト（純粋関数のみ、ネットワーク不要）。"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from alerts import AlertConfig, evaluate_alerts, evaluate_all_alerts, load_alert_config
from data import Stock
from news import NewsItem

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 13, 8, 0, tzinfo=JST)
STOCK = Stock(name="テスト銘柄", code="1234", department="scout")


def make_df(closes, volumes=None):
    index = pd.date_range("2026-10-01", periods=len(closes), freq="B")
    data = {"Close": closes}
    if volumes is not None:
        data["Volume"] = volumes
    return pd.DataFrame(data, index=index)


def kinds(alerts):
    return [a.kind for a in alerts]


def test_volume_surge():
    closes = [100.0] * 21
    volumes = [1000] * 20 + [2500]  # 直近20日平均の2.5倍
    alerts = evaluate_alerts(STOCK, make_df(closes, volumes), config=AlertConfig(), now=NOW)
    assert "volume_surge" in kinds(alerts)
    alert = next(a for a in alerts if a.kind == "volume_surge")
    assert alert.details["ratio"] == 2.5


def test_volume_no_surge_below_threshold():
    closes = [100.0] * 21
    volumes = [1000] * 20 + [1500]
    alerts = evaluate_alerts(STOCK, make_df(closes, volumes), config=AlertConfig(), now=NOW)
    assert "volume_surge" not in kinds(alerts)


def test_volume_insufficient_data():
    df = make_df([100.0] * 5, [1000, 1000, 1000, 1000, 99999])
    alerts = evaluate_alerts(STOCK, df, config=AlertConfig(), now=NOW)
    assert "volume_surge" not in kinds(alerts)


def test_price_move_up_and_down():
    up = evaluate_alerts(STOCK, make_df([100.0, 106.0]), config=AlertConfig(), now=NOW)
    assert "price_move" in kinds(up)
    down = evaluate_alerts(STOCK, make_df([100.0, 94.0]), config=AlertConfig(), now=NOW)
    assert "price_move" in kinds(down)
    small = evaluate_alerts(STOCK, make_df([100.0, 103.0]), config=AlertConfig(), now=NOW)
    assert "price_move" not in kinds(small)


def test_ma_cross_up():
    # 25日間100円で横ばい → MA25=100。最終日に101円で上抜け
    # （前日比は+1%なので price_move は出ない）
    closes = [100.0] * 25 + [101.0]
    alerts = evaluate_alerts(STOCK, make_df(closes), config=AlertConfig(), now=NOW)
    assert "ma_cross_up" in kinds(alerts)
    assert "ma_cross_down" not in kinds(alerts)


def test_ma_cross_down():
    closes = [100.0] * 25 + [99.0]
    alerts = evaluate_alerts(STOCK, make_df(closes), config=AlertConfig(), now=NOW)
    assert "ma_cross_down" in kinds(alerts)


def test_ma_no_cross_when_staying_above():
    closes = [100.0] * 24 + [101.0, 102.0]
    alerts = evaluate_alerts(STOCK, make_df(closes), config=AlertConfig(), now=NOW)
    assert "ma_cross_up" not in kinds(alerts)


def test_disclosure_recent_only():
    recent = NewsItem(
        "決算短信", NOW - timedelta(days=1), "TDnet適時開示",
        "https://example.com/1.pdf", "disclosure", code="1234",
    )
    old = NewsItem(
        "古い開示", NOW - timedelta(days=10), "TDnet適時開示",
        "https://example.com/2.pdf", "disclosure", code="1234",
    )
    alerts = evaluate_alerts(
        STOCK, make_df([100.0, 100.0]), disclosures=[recent, old],
        config=AlertConfig(), now=NOW,
    )
    disclosure_alerts = [a for a in alerts if a.kind == "disclosure"]
    assert len(disclosure_alerts) == 1
    assert "決算短信" in disclosure_alerts[0].message


def test_disclosure_none_means_no_check():
    alerts = evaluate_alerts(STOCK, make_df([100.0, 100.0]), disclosures=None, now=NOW)
    assert "disclosure" not in kinds(alerts)


def test_empty_df_no_crash():
    assert evaluate_alerts(STOCK, pd.DataFrame(), disclosures=[], now=NOW) == []
    assert evaluate_alerts(STOCK, None, disclosures=None, now=NOW) == []


def test_custom_thresholds():
    config = AlertConfig(price_change_pct=3.0, volume_surge_ratio=1.2)
    closes = [100.0] * 20 + [104.0]
    volumes = [1000] * 20 + [1300]
    alerts = evaluate_alerts(STOCK, make_df(closes, volumes), config=config, now=NOW)
    assert "price_move" in kinds(alerts)
    assert "volume_surge" in kinds(alerts)


def test_load_alert_config(tmp_path):
    path = tmp_path / "alerts.yaml"
    path.write_text("price_change_pct: 3.5\nma_days: 5\n", encoding="utf-8")
    config = load_alert_config(path)
    assert config.price_change_pct == 3.5
    assert config.ma_days == 5
    assert config.volume_surge_ratio == 2.0  # 未指定は既定値


def test_load_alert_config_missing_file(tmp_path):
    config = load_alert_config(tmp_path / "nope.yaml")
    assert config == AlertConfig()


def test_evaluate_all_alerts():
    other = Stock(name="別銘柄", code="5678", department="jissen")
    histories = {
        "1234": make_df([100.0, 110.0]),
        "5678": make_df([100.0, 101.0]),
    }
    alerts = evaluate_all_alerts(
        [STOCK, other], histories, disclosures_by_code={}, config=AlertConfig(), now=NOW
    )
    assert [a.code for a in alerts] == ["1234"]


def test_price_move_us_stock_dollar_display():
    us = Stock(name="エヌビディア", code="NVDA", department="jissen")
    alerts = evaluate_alerts(us, make_df([100.0, 110.0]), config=AlertConfig(), now=NOW)
    alert = next(a for a in alerts if a.kind == "price_move")
    assert "110.00ドル" in alert.message
    assert "円" not in alert.message
