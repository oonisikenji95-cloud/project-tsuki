"""Project 月 ニュース・適時開示モジュール（第2段階）。

- ニュース: yfinance（Yahoo Finance）の Ticker.news / get_news から取得
- 適時開示: やのしん TDnet WEB-API（非公式・無料・認証不要）から取得
  https://webapi.yanoshin.jp/ （複数銘柄を1リクエストでまとめて取得）

どちらも無料データのため、遅延・欠落・誤りを含む場合があります。
リンク先の内容は未検証です。投資判断の際は公式情報で必ず確認してください。
取得に失敗した場合は例外を投げず、None を返します（空リストは「件数0件」）。
"""

from __future__ import annotations

import json
import urllib.request
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

# data.py（同じ app/ 配下）を読み込めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import is_japanese_code, ticker_for  # noqa: E402

JST = timezone(timedelta(hours=9))

TDNET_API_BASE = "https://webapi.yanoshin.jp/webapi/tdnet/list"
USER_AGENT = "ProjectTsuki/0.2 (personal stock dashboard)"


@dataclass
class NewsItem:
    """ニュース／適時開示1件。"""

    title: str
    published_at: datetime | None  # JST の aware datetime。不明なら None
    source: str  # 出典（媒体名、または「TDnet適時開示」）
    url: str
    kind: str  # "news" or "disclosure"
    code: str = ""  # 銘柄コード（分かる場合）

    def is_recent(self, days: int = 3, now: datetime | None = None) -> bool:
        """直近 days 日以内に公開されたかどうか（朝のまとめ用の新着判定）。"""
        if self.published_at is None:
            return False
        now = now or datetime.now(JST)
        return now - timedelta(days=days) <= self.published_at <= now + timedelta(days=1)


# --- 日時パース ---


def _parse_datetime(value) -> datetime | None:
    """ISO文字列・epoch秒・'YYYY-MM-DD HH:MM:SS' を JST の datetime にする。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc).astimezone(JST)
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    # ISO 8601（末尾 Z 対応）
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=JST)
        return dt.astimezone(JST)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=JST)
        except ValueError:
            continue
    return None


# --- ニュース（yfinance） ---


def parse_yfinance_news(raw: list | None, code: str = "") -> list[NewsItem]:
    """yfinance のニュース一覧を NewsItem に変換する。

    新形式（{"content": {...}}）と旧形式（フラットな辞書）の両方に対応。
    タイトルかリンクが無い項目は除外する。新しい順に並べ替える。
    """
    items: list[NewsItem] = []
    for entry in raw or []:
        if not isinstance(entry, dict):
            continue
        content = entry.get("content") if isinstance(entry.get("content"), dict) else entry

        title = content.get("title")
        url = None
        for key in ("canonicalUrl", "clickThroughUrl"):
            value = content.get(key)
            if isinstance(value, dict) and value.get("url"):
                url = value["url"]
                break
            if isinstance(value, str) and value:
                url = value
                break
        if not url:
            url = content.get("link") or entry.get("link")

        provider = content.get("provider")
        if isinstance(provider, dict):
            source = provider.get("displayName") or "Yahoo Finance"
        else:
            source = content.get("publisher") or entry.get("publisher") or "Yahoo Finance"

        published = _parse_datetime(
            content.get("pubDate")
            or content.get("displayTime")
            or content.get("providerPublishTime")
            or entry.get("providerPublishTime")
        )

        if not title or not url:
            continue
        items.append(
            NewsItem(
                title=str(title),
                published_at=published,
                source=str(source),
                url=str(url),
                kind="news",
                code=code,
            )
        )

    items.sort(key=lambda i: i.published_at or datetime.min.replace(tzinfo=JST), reverse=True)
    return items


def fetch_news(code: str, limit: int = 10) -> list[NewsItem] | None:
    """1銘柄のニュースを取得する。失敗時は None、0件なら空リスト。"""
    import yfinance as yf

    try:
        ticker = yf.Ticker(ticker_for(code))
        if hasattr(ticker, "get_news"):
            raw = ticker.get_news(count=limit)
        else:
            raw = ticker.news
    except Exception:
        return None
    return parse_yfinance_news(raw, code=code)[:limit]


def fetch_all_news(codes: list[str] | tuple[str, ...], limit: int = 10) -> dict[str, list[NewsItem] | None]:
    """全銘柄のニュースを並行取得する（同時接続は最大4件に抑える）。"""
    from concurrent.futures import ThreadPoolExecutor

    if not codes:
        return {}
    with ThreadPoolExecutor(max_workers=min(len(codes), 4)) as executor:
        results = executor.map(lambda code: fetch_news(code, limit=limit), codes)
    return dict(zip(codes, results))


# --- 適時開示（やのしん TDnet WEB-API） ---


def _normalize_company_code(company_code: str) -> str:
    """TDnet の5桁コード（例: 94340, 446A0）を4桁の証券コードに戻す。"""
    code = str(company_code or "").strip()
    if len(code) == 5 and code.endswith("0"):
        return code[:4]
    return code


def parse_tdnet(payload: dict | None) -> list[NewsItem]:
    """やのしん TDnet WEB-API の JSON（json / json2 両形式）を変換する。"""
    items: list[NewsItem] = []
    for entry in (payload or {}).get("items") or []:
        if not isinstance(entry, dict):
            continue
        data = entry.get("TDnet") if isinstance(entry.get("TDnet"), dict) else entry
        title = data.get("title")
        url = data.get("document_url")
        if not title or not url:
            continue
        items.append(
            NewsItem(
                title=str(title),
                published_at=_parse_datetime(data.get("pubdate")),
                source="TDnet適時開示",
                url=str(url),
                kind="disclosure",
                code=_normalize_company_code(data.get("company_code", "")),
            )
        )
    items.sort(key=lambda i: i.published_at or datetime.min.replace(tzinfo=JST), reverse=True)
    return items


def fetch_disclosures(
    codes: list[str] | tuple[str, ...], limit: int = 100, timeout: int = 15
) -> dict[str, list[NewsItem]] | None:
    """複数銘柄の適時開示を1リクエストで取得し、銘柄コードごとに分ける。

    TDnet は日本株のみが対象のため、米国株（NVDA 等）は取得をスキップし
    空リストを返す（エラーにはしない）。
    日本株の取得に失敗した場合は None。成功時は全銘柄分のキーを持つ辞書
    （0件・対象外は空リスト）。
    アクセス頻度に配慮し、呼び出し側でキャッシュすること。
    """
    if not codes:
        return {}
    japanese_codes = [code for code in codes if is_japanese_code(code)]
    if not japanese_codes:
        return {code: [] for code in codes}
    key = "-".join(japanese_codes)
    url = f"{TDNET_API_BASE}/{key}.json2?limit={int(limit)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None

    grouped: dict[str, list[NewsItem]] = {code: [] for code in codes}
    for item in parse_tdnet(payload):
        if item.code in grouped:
            grouped[item.code].append(item)
    return grouped
