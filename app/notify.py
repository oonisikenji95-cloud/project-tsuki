"""Project 月 通知モジュール（第3段階）。

毎朝のまとめを外部へ送るための仕組みです。送信は任意設定で、
環境変数が設定されている場合のみ送ります。設定が無ければ何も送りません。

対応する送信先:
- 汎用 Webhook: 環境変数 TSUKI_WEBHOOK_URL に JSON {"text": ...} を POST
- LINE Messaging API: 環境変数 LINE_CHANNEL_ACCESS_TOKEN と
  LINE_USER_ID（送信先のユーザーID／グループID）が両方ある場合に push 送信
  ※ LINE Notify はサービス終了のため使っていません。

トークンやURLはコードやリポジトリに書かず、環境変数（.env 等）で渡してください。
.env.example を参考にしてください。
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass

LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_TEXT_LIMIT = 5000  # LINE のテキストメッセージ上限


@dataclass
class NotifyResult:
    """通知1件の結果。"""

    channel: str  # "webhook" or "line"
    ok: bool
    detail: str = ""


def _post_json(url: str, payload: dict, headers: dict | None = None, timeout: int = 15, opener=None) -> None:
    """JSON を POST する。失敗時は例外を投げる（呼び出し側で捕捉）。"""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    open_fn = opener or urllib.request.urlopen
    with open_fn(request, timeout=timeout) as response:
        response.read()


def send_webhook(text: str, url: str, opener=None) -> NotifyResult:
    try:
        _post_json(url, {"text": text}, opener=opener)
    except Exception as e:
        return NotifyResult("webhook", False, str(e))
    return NotifyResult("webhook", True)


def send_line(text: str, token: str, to_id: str, opener=None) -> NotifyResult:
    payload = {
        "to": to_id,
        "messages": [{"type": "text", "text": text[:LINE_TEXT_LIMIT]}],
    }
    headers = {"Authorization": f"Bearer {token}"}
    try:
        _post_json(LINE_PUSH_URL, payload, headers=headers, opener=opener)
    except Exception as e:
        return NotifyResult("line", False, str(e))
    return NotifyResult("line", True)


def send_notifications(
    text: str,
    env: dict | None = None,
    opener=None,
) -> list[NotifyResult]:
    """環境変数で設定された送信先へだけ送る。

    設定が何も無ければ空リストを返し、送信は行わない。
    一部が失敗しても例外は投げず、結果リストに失敗として残す。
    """
    env = os.environ if env is None else env
    results: list[NotifyResult] = []

    webhook_url = (env.get("TSUKI_WEBHOOK_URL") or "").strip()
    if webhook_url:
        results.append(send_webhook(text, webhook_url, opener=opener))

    line_token = (env.get("LINE_CHANNEL_ACCESS_TOKEN") or "").strip()
    line_to = (env.get("LINE_USER_ID") or env.get("LINE_TO_ID") or "").strip()
    if line_token and line_to:
        results.append(send_line(text, line_token, line_to, opener=opener))

    return results
