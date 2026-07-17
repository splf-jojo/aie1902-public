#!/usr/bin/env python3
"""Batch annotation for photo comments with 6 normalized parameters (0..1).

Parameters included:
1) emotional_intensity
2) positivity
3) humor_strength
5) meme_strength
6) text_overlay_density
10) controversy_trigger
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> bool:
        return False

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

FEATURES = [
    "emotional_intensity",
    "positivity",
    "humor_strength",
    "meme_strength",
    "text_overlay_density",
    "controversy_trigger",
]
DEFAULT_FEATURES = {name: 0.0 for name in FEATURES}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def chunked(seq: Sequence[Dict], size: int) -> Iterable[List[Dict]]:
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])


def as_float(value: object, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def clamp01(value: object) -> float:
    return max(0.0, min(1.0, as_float(value, 0.0)))


def to_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def load_rows(input_path: Path) -> List[Dict]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("data", [])
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []
    if not isinstance(rows, list):
        raise ValueError("Input JSON must be a list or dict with key 'data'.")
    return rows


def collect_photo_samples(rows: Sequence[Dict]) -> List[Dict]:
    samples: List[Dict] = []
    for idx, row in enumerate(rows):
        image_reply = row.get("image_reply")
        if not image_reply:
            continue
        image_path = Path(str(image_reply))
        if not image_path.exists():
            continue
        samples.append(
            {
                "input_id": f"row_{idx}",
                "source_row_index": idx,
                "comment_id": str(row.get("id", "")),
                "post_id": str(row.get("post_id", "")),
                "group": str(row.get("group", "")),
                "likes": row.get("likes"),
                "image_path": str(image_path),
            }
        )
    return samples


def normalize_annotation(raw: Dict) -> Dict:
    return {name: clamp01(raw.get(name)) for name in FEATURES}


def annotate_batch(client, model: str, detail: str, batch: Sequence[Dict]) -> Dict[str, Dict]:
    manifest = [{"input_id": item["input_id"]} for item in batch]
    prompt = (
        "You are a strict image annotator for social-media comment images.\n"
        "Return JSON only.\n\n"
        "Output schema:\n"
        "{\n"
        '  "annotations": [\n'
        "    {\n"
        '      "input_id": "string",\n'
        '      "emotional_intensity": 0.0,\n'
        '      "positivity": 0.0,\n'
        '      "humor_strength": 0.0,\n'
        '      "meme_strength": 0.0,\n'
        '      "text_overlay_density": 0.0,\n'
        '      "controversy_trigger": 0.0\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "All values must be in [0,1].\n"
        "No extra keys.\n"
        "Return one annotation per input_id.\n\n"
        "Feature definitions:\n"
        "- emotional_intensity: strength of visible emotional expression.\n"
        "- positivity: positive emotional tone.\n"
        "- humor_strength: humor cue strength.\n"
        "- meme_strength: how strongly it matches meme-like format/style.\n"
        "- text_overlay_density: estimated share of image covered by text.\n"
        "- controversy_trigger: potential to trigger argument/debate.\n\n"
        f"Batch manifest:\n{json.dumps(manifest, ensure_ascii=False, indent=2)}"
    )

    content: List[Dict] = [{"type": "text", "text": prompt}]
    for item in batch:
        content.append({"type": "text", "text": f"input_id: {item['input_id']}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": to_data_url(Path(item["image_path"])), "detail": detail},
            }
        )

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": content},
        ],
    )
    raw = response.choices[0].message.content or "{}"
    parsed = json.loads(raw)

    out: Dict[str, Dict] = {}
    for ann in parsed.get("annotations", []):
        if not isinstance(ann, dict):
            continue
        input_id = str(ann.get("input_id", "")).strip()
        if not input_id:
            continue
        out[input_id] = normalize_annotation(ann)
    return out


def read_existing(output_path: Path) -> Dict[str, Dict]:
    if not output_path.exists():
        return {}
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    annotations = payload.get("annotations", [])
    if not isinstance(annotations, list):
        return {}
    out: Dict[str, Dict] = {}
    for row in annotations:
        if not isinstance(row, dict):
            continue
        key = str(row.get("input_id", "")).strip()
        if key:
            out[key] = row
    return out


def write_output(output_path: Path, meta: Dict, merged: Dict[str, Dict]) -> None:
    ordered = sorted(merged.values(), key=lambda x: int(x.get("source_row_index", 10**9)))
    payload = {"meta": meta, "annotations": ordered}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch annotate photo comments (core 6 features).")
    parser.add_argument("--input", default="dataset.json", help="Input dataset JSON.")
    parser.add_argument(
        "--output",
        default="graphing/photo_scores.json",
        help="Output JSON.",
    )
    parser.add_argument("--model", default="gpt-4.1-mini", help="OpenAI model name.")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of images per request.")
    parser.add_argument("--detail", default="low", choices=["low", "high", "auto"], help="Vision detail.")
    parser.add_argument("--max-items", type=int, default=0, help="Limit image count. 0 = all.")
    parser.add_argument("--sleep-seconds", type=float, default=0.0, help="Pause between batches.")
    parser.add_argument("--max-retries", type=int, default=3, help="Retry count per batch.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing output file.")
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0.")

    if OpenAI is None:
        raise RuntimeError("openai package is not installed. Install with: pip install openai")

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    input_path = Path(args.input)
    output_path = Path(args.output)
    rows = load_rows(input_path)
    samples = collect_photo_samples(rows)
    if args.max_items > 0:
        samples = samples[: args.max_items]
    if not samples:
        raise RuntimeError("No rows with valid image_reply found.")

    client = OpenAI(api_key=api_key)

    existing = {} if args.no_resume else read_existing(output_path)
    merged: Dict[str, Dict] = dict(existing)
    pending = [s for s in samples if s["input_id"] not in merged]

    created_at = utc_now_iso()
    if output_path.exists() and not args.no_resume:
        try:
            old_payload = json.loads(output_path.read_text(encoding="utf-8"))
            created_at = str(old_payload.get("meta", {}).get("created_at", created_at))
        except json.JSONDecodeError:
            pass

    print(f"Total photo comments: {len(samples)} | pending: {len(pending)}")

    batches = list(chunked(pending, args.batch_size))
    for b_idx, batch in enumerate(batches, start=1):
        print(f"Batch {b_idx}/{len(batches)} size={len(batch)}")
        batch_out: Dict[str, Dict] = {}
        last_error: Exception | None = None

        for attempt in range(1, args.max_retries + 1):
            try:
                batch_out = annotate_batch(client=client, model=args.model, detail=args.detail, batch=batch)
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"  attempt {attempt}/{args.max_retries} failed: {exc}")
                if attempt < args.max_retries:
                    time.sleep(1.5)

        if last_error is not None:
            raise RuntimeError(f"Batch {b_idx} failed: {last_error}") from last_error

        for src in batch:
            scores = batch_out.get(src["input_id"], dict(DEFAULT_FEATURES))
            merged[src["input_id"]] = {
                "input_id": src["input_id"],
                "source_row_index": src["source_row_index"],
                "comment_id": src["comment_id"],
                "post_id": src["post_id"],
                "group": src["group"],
                "likes": src["likes"],
                "image_path": src["image_path"],
                **scores,
                "model": args.model,
            }

        meta = {
            "created_at": created_at,
            "updated_at": utc_now_iso(),
            "input_path": str(input_path),
            "output_path": str(output_path),
            "model": args.model,
            "batch_size": args.batch_size,
            "detail": args.detail,
            "features": FEATURES,
            "value_range": [0, 1],
            "total_photo_rows": len(samples),
            "annotated_rows": len(merged),
            "pending_rows": max(0, len(samples) - len(merged)),
        }
        write_output(output_path, meta, merged)

        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    print(f"Done. Output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
