#!/usr/bin/env python3
"""Export minimally redacted Bilibili comments from an authorized source.

No cookies, account identifiers, or scraped data are stored in this repository.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d ()-]{7,}\d)(?!\d)")
WHITESPACE_RE = re.compile(r"\s+")


def redact_text(value: Any) -> str:
    """Reduce obvious direct identifiers; always perform a manual privacy review."""
    text = WHITESPACE_RE.sub(" ", str(value or "")).strip()
    text = EMAIL_RE.sub("[redacted-email]", text)
    return PHONE_RE.sub("[redacted-phone]", text)


def request_json(response: requests.Response, description: str) -> dict[str, Any]:
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("code") != 0:
        message = payload.get("message", "unknown API error") if isinstance(payload, dict) else "invalid JSON"
        raise RuntimeError(f"{description} failed: {message}")
    return payload


def resolve_aid(bvid: str, headers: dict[str, str]) -> int:
    response = requests.get(
        "https://api.bilibili.com/x/web-interface/view",
        params={"bvid": bvid},
        headers=headers,
        timeout=20,
    )
    payload = request_json(response, "Video lookup")
    aid = payload.get("data", {}).get("aid")
    if not isinstance(aid, int):
        raise RuntimeError("Video lookup did not return a numeric aid.")
    return aid


def collect_comments(
    *,
    bvid: str,
    aid: int,
    cookie: str,
    max_pages: int,
    delay_seconds: float,
) -> list[dict[str, Any]]:
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": f"https://www.bilibili.com/video/{bvid}",
        "Origin": "https://www.bilibili.com",
        "Cookie": cookie,
    }
    records: list[dict[str, Any]] = []

    for page_num in range(1, max_pages + 1):
        response = requests.get(
            "https://api.bilibili.com/x/v2/reply",
            params={"oid": aid, "type": 1, "pn": page_num, "ps": 20, "mode": 3, "jsonp": "jsonp"},
            headers=headers,
            timeout=20,
        )
        payload = request_json(response, f"Comments request for page {page_num}")
        replies = payload.get("data", {}).get("replies") or []
        if not isinstance(replies, list):
            raise RuntimeError("Comments response has an unexpected format.")
        if not replies:
            break

        for reply in replies:
            if not isinstance(reply, dict):
                continue
            content = reply.get("content") if isinstance(reply.get("content"), dict) else {}
            records.append(
                {
                    "bvid": bvid,
                    "page": page_num,
                    "text_redacted": redact_text(content.get("message")),
                    "likes": reply.get("like", 0),
                    "reply_count": reply.get("rcount", 0),
                }
            )

        if len(replies) < 20:
            break
        if delay_seconds > 0 and page_num < max_pages:
            time.sleep(delay_seconds)

    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect minimally redacted comments from an authorized Bilibili source.")
    parser.add_argument("--bvid", required=True, help="Bilibili BV identifier, for example BVxxxxxxxxxx.")
    parser.add_argument("--output", default="private_data/bilibili_comments.csv", help="Ignored local CSV output path.")
    parser.add_argument("--max-pages", type=int, default=1, help="Maximum page count; default is 1.")
    parser.add_argument("--delay-seconds", type=float, default=1.0, help="Delay between page requests.")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    if args.max_pages <= 0:
        raise SystemExit("--max-pages must be greater than zero.")
    if args.delay_seconds < 0:
        raise SystemExit("--delay-seconds cannot be negative.")

    cookie = os.getenv("BILIBILI_COOKIE", "").strip()
    if not cookie:
        raise SystemExit("BILIBILI_COOKIE is not set. Add it only to your local .env file.")

    lookup_headers = {"User-Agent": "Mozilla/5.0", "Referer": f"https://www.bilibili.com/video/{args.bvid}"}
    aid = resolve_aid(args.bvid, lookup_headers)
    records = collect_comments(
        bvid=args.bvid,
        aid=aid,
        cookie=cookie,
        max_pages=args.max_pages,
        delay_seconds=args.delay_seconds,
    )
    if not records:
        print("No comments were returned.")
        return 0

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["bvid", "page", "text_redacted", "likes", "reply_count"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} redacted comments to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
