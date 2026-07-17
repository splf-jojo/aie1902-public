#!/usr/bin/env python3
"""Build zero-shot dataset using local OpenAI CLIP (no OpenAI API).

Fills:
- row['clip_sentiment']
- row['clip_comment_descriptiont']
- row['metadata']['clip_post_description']
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
except Exception as exc:  # pragma: no cover
    print("ERROR: missing dependencies for local CLIP inference.", file=sys.stderr)
    print("Install: pip install torch transformers pillow", file=sys.stderr)
    print(f"Details: {exc}", file=sys.stderr)
    raise SystemExit(1)

SENTIMENT_PROMPTS: Dict[str, Sequence[str]] = {
    "humor": (
        "a funny animal meme",
        "a humorous pet reaction image",
        "a playful joke image with an animal",
    ),
    "positive": (
        "a cute happy animal",
        "a wholesome pet moment",
        "an adorable animal scene",
    ),
    "neutral": (
        "a neutral documentary style animal image",
        "an informational image about an animal",
        "a standard animal photo with no strong emotion",
    ),
    "negative": (
        "a disturbing or sad animal image",
        "an angry or threatening animal scene",
        "an unpleasant animal situation",
    ),
}

POST_DESCRIPTION_CANDIDATES: Sequence[str] = (
    "An animal is shown in a close-up portrait.",
    "An animal is being handled, washed, or groomed.",
    "A pet is resting indoors.",
    "A pet is playing or being active.",
    "An animal appears outdoors in nature.",
    "A person is interacting with an animal.",
    "A group of animals is visible.",
    "An animal appears in a farm or stable setting.",
    "A pet appears in a home environment.",
    "The scene focuses on a humorous animal moment.",
    "The image looks like a general animal social-media frame.",
)

COMMENT_DESCRIPTION_CANDIDATES: Sequence[str] = (
    "A humorous animal meme image.",
    "A cute animal reaction image.",
    "A sticker or emoji-style reaction image.",
    "A screenshot of text-heavy comments.",
    "A close-up image of an animal face.",
    "A pet reaction image expressing surprise.",
    "A pet reaction image expressing joy.",
    "A neutral screenshot or static image.",
    "An edited meme with overlaid text.",
    "A social-media comment image with mixed text and visuals.",
)


def sorted_comment_images(post_id: str) -> List[Path]:
    pattern = f"photos/{post_id}/comment_*.jpg"
    files = [Path(p) for p in glob.glob(pattern)]

    def key_fn(p: Path) -> int:
        m = re.search(r"comment_(\d+)", p.name)
        return int(m.group(1)) if m else 10**9

    return sorted(files, key=key_fn)


def build_prompt_lookup(prompt_groups: Dict[str, Sequence[str]]) -> Tuple[List[str], List[str]]:
    flat_prompts: List[str] = []
    owners: List[str] = []
    for label, prompts in prompt_groups.items():
        for p in prompts:
            flat_prompts.append(p)
            owners.append(label)
    return flat_prompts, owners


class ClipZeroShot:
    def __init__(self, model_id: str) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_id)

        self.sentiment_prompts, self.sentiment_owner = build_prompt_lookup(SENTIMENT_PROMPTS)

    def _score(self, image_path: Path, prompts: Sequence[str]) -> torch.Tensor:
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(text=list(prompts), images=image, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits_per_image[0]
            probs = logits.softmax(dim=0)
        return probs.detach().cpu()

    def predict_sentiment(self, image_path: Path) -> str:
        probs = self._score(image_path, self.sentiment_prompts)
        best_idx = int(torch.argmax(probs).item())
        return self.sentiment_owner[best_idx]

    def pick_description(self, image_path: Path, candidates: Sequence[str]) -> str:
        probs = self._score(image_path, candidates)
        best_idx = int(torch.argmax(probs).item())
        return candidates[best_idx]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build zero-shot dataset using local OpenAI CLIP.")
    parser.add_argument("--input", default="dataset.json", help="Input dataset path")
    parser.add_argument("--output", default="dataset_zero_shot_clip_local.json", help="Output dataset path")
    parser.add_argument("--model-id", default="openai/clip-vit-base-patch32", help="CLIP model id")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return 1

    with input_path.open("r", encoding="utf-8") as f:
        root = json.load(f)

    rows: List[Dict] = root.get("data", [])
    if not isinstance(rows, list):
        print("ERROR: dataset JSON must contain key 'data' (list)", file=sys.stderr)
        return 1

    by_post: Dict[str, List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_post[row.get("post_id", "")].append(idx)

    post_video_path: Dict[str, Optional[Path]] = {}
    for post_id, idxs in by_post.items():
        video_rel = rows[idxs[0]].get("metadata", {}).get("video_image") if idxs else None
        if video_rel:
            path = Path(video_rel)
            post_video_path[post_id] = path if path.exists() else None
        else:
            post_video_path[post_id] = None

    comment_image_for_row: Dict[int, Optional[Path]] = {}
    image_comment_types = {"mixed", "meme_image"}

    for post_id, idxs in by_post.items():
        cimgs = sorted_comment_images(post_id)
        ptr = 0
        for idx in idxs:
            ctype = str(rows[idx].get("comment_type", "")).strip().lower()
            if ctype in image_comment_types and ptr < len(cimgs):
                comment_image_for_row[idx] = cimgs[ptr]
                ptr += 1
            else:
                comment_image_for_row[idx] = None

    clip = ClipZeroShot(args.model_id)

    post_cache: Dict[str, Dict[str, str]] = {}
    for post_id in sorted(by_post.keys(), key=lambda x: int(x.split("_")[1]) if "_" in x else 10**9):
        p = post_video_path.get(post_id)
        if p is None:
            post_cache[post_id] = {
                "clip_post_description": "Video frame is not available.",
                "clip_sentiment": "neutral",
            }
            continue

        print(f"[POST] {post_id} -> {p}")
        try:
            desc = clip.pick_description(p, POST_DESCRIPTION_CANDIDATES)
            sent = clip.predict_sentiment(p)
        except Exception as exc:
            print(f"WARN: failed post inference {post_id}: {exc}", file=sys.stderr)
            desc = "No clear visual description."
            sent = "neutral"

        post_cache[post_id] = {
            "clip_post_description": desc,
            "clip_sentiment": sent,
        }

    comment_cache: Dict[str, Dict[str, str]] = {}
    unique_comment_paths = sorted({str(p) for p in comment_image_for_row.values() if p is not None})

    for p_str in unique_comment_paths:
        p = Path(p_str)
        print(f"[COMMENT] {p}")
        try:
            desc = clip.pick_description(p, COMMENT_DESCRIPTION_CANDIDATES)
            sent = clip.predict_sentiment(p)
        except Exception as exc:
            print(f"WARN: failed comment inference {p}: {exc}", file=sys.stderr)
            desc = "No clear visual description."
            sent = "neutral"

        comment_cache[p_str] = {
            "clip_comment_descriptiont": desc,
            "clip_sentiment": sent,
        }

    for idx, row in enumerate(rows):
        post_id = row.get("post_id", "")
        post_info = post_cache.get(
            post_id,
            {"clip_post_description": "No clear visual description.", "clip_sentiment": "neutral"},
        )

        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            row["metadata"] = metadata

        metadata["clip_post_description"] = post_info["clip_post_description"]

        cpath = comment_image_for_row.get(idx)
        if cpath is not None and str(cpath) in comment_cache:
            c_info = comment_cache[str(cpath)]
            row["clip_comment_descriptiont"] = c_info["clip_comment_descriptiont"]
            row["clip_sentiment"] = c_info["clip_sentiment"]
        else:
            row["clip_comment_descriptiont"] = "No comment image provided."
            row["clip_sentiment"] = post_info["clip_sentiment"]

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(root, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Saved: {output_path}")
    print(f"Rows: {len(rows)}")
    print(f"Posts labeled: {len(post_cache)}")
    print(f"Comment images labeled: {len(unique_comment_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
