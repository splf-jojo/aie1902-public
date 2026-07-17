#!/usr/bin/env python3
"""Compute feature contribution for popular vs unpopular and draw charts.

Input format:
- JSON list, or
- JSON object with key "annotations" containing a list

Expected fields per row:
- group (contains "popular" or "unpopular")
- emotional_intensity, positivity, humor_strength,
  meme_strength, text_overlay_density, controversy_trigger
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

FEATURES = [
    "emotional_intensity",
    "positivity",
    "humor_strength",
    "meme_strength",
    "text_overlay_density",
    "controversy_trigger",
]


def mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def pearson(x: List[float], y: List[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    mx = mean(x)
    my = mean(y)
    sxx = sum((xi - mx) ** 2 for xi in x)
    syy = sum((yi - my) ** 2 for yi in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    return sxy / math.sqrt(sxx * syy)


def clamp01(v: float) -> float:
    if v < 0:
        return 0.0
    if v > 1:
        return 1.0
    return v


def load_rows(path: Path) -> List[Dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("annotations", [])
    else:
        rows = payload
    if not isinstance(rows, list):
        raise ValueError("Input JSON must be list or object with key 'annotations'.")
    return rows


def resolve_input_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    script_dir = Path(__file__).resolve().parent
    alt = script_dir / raw_path
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Input JSON not found: {raw_path}")


def resolve_output_dir(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    root_candidate = (project_root / p).resolve()
    if root_candidate.parent.exists():
        return root_candidate

    cwd_candidate = (Path.cwd() / p).resolve()
    if cwd_candidate.parent.exists():
        return cwd_candidate

    return root_candidate


def prepare(rows: List[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        group = str(row.get("group", "")).lower()
        if "unpopular" in group:
            y = 0.0
        elif "popular" in group:
            y = 1.0
        else:
            continue

        item = {"y": y}
        ok = True
        for feature in FEATURES:
            try:
                item[feature] = clamp01(float(row.get(feature, 0.0)))
            except (TypeError, ValueError):
                ok = False
                break
        if ok:
            out.append(item)
    return out


def compute_contribution(clean_rows: List[Dict]) -> List[Dict]:
    y = [r["y"] for r in clean_rows]
    result: List[Dict] = []
    for feature in FEATURES:
        xs = [r[feature] for r in clean_rows]
        x_pop = [r[feature] for r in clean_rows if r["y"] == 1.0]
        x_unp = [r[feature] for r in clean_rows if r["y"] == 0.0]
        r_pb = pearson(xs, y)
        mean_pop = mean(x_pop)
        mean_unp = mean(x_unp)
        diff = mean_pop - mean_unp
        result.append(
            {
                "feature": feature,
                "mean_popular": mean_pop,
                "mean_unpopular": mean_unp,
                "diff_popular_minus_unpopular": diff,
                "point_biserial_r": r_pb,
                "abs_r": abs(r_pb),
            }
        )

    result.sort(key=lambda d: d["abs_r"], reverse=True)
    max_abs = max((d["abs_r"] for d in result), default=0.0)
    for row in result:
        row["contribution_0_1"] = (row["abs_r"] / max_abs) if max_abs > 0 else 0.0
    return result


def save_csv(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "feature",
                "mean_popular",
                "mean_unpopular",
                "diff_popular_minus_unpopular",
                "point_biserial_r",
                "abs_r",
                "contribution_0_1",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in row.items()
                    if k in writer.fieldnames
                }
            )


def plot_contribution_bar(rows: List[Dict], out_path: Path) -> None:
    features = [r["feature"] for r in rows]
    contrib = [r["contribution_0_1"] for r in rows]
    signs = [r["diff_popular_minus_unpopular"] for r in rows]
    colors = ["#1f77b4" if s >= 0 else "#d62728" for s in signs]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(features, contrib, color=colors, alpha=0.9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Contribution (normalized to 0..1)")
    ax.set_title("Feature Contribution to Popular vs Unpopular")
    ax.grid(axis="x", alpha=0.25)

    for bar, row in zip(bars, rows):
        x = bar.get_width()
        ax.text(
            min(1.02, x + 0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{x:.3f} (r={row['point_biserial_r']:.3f})",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_group_means(rows: List[Dict], out_path: Path) -> None:
    ordered = sorted(rows, key=lambda d: d["feature"])
    labels = [r["feature"] for r in ordered]
    mean_pop = [r["mean_popular"] for r in ordered]
    mean_unp = [r["mean_unpopular"] for r in ordered]

    x = list(range(len(labels)))
    w = 0.38

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar([xi - w / 2 for xi in x], mean_pop, width=w, label="popular", color="#1f77b4")
    ax.bar([xi + w / 2 for xi in x], mean_unp, width=w, label="unpopular", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score (0..1)")
    ax.set_title("Mean Feature Values by Group")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Contribution analysis + 2 charts.")
    parser.add_argument(
        "--input",
        default="photo_scores.json",
        help="Input JSON with scores.",
    )
    parser.add_argument(
        "--out-dir",
        default="graphing/plots",
        help="Output folder for csv/charts.",
    )
    args = parser.parse_args()

    if plt is None:
        raise RuntimeError("matplotlib is not installed. Install with: pip install matplotlib")

    input_path = resolve_input_path(args.input)
    rows = load_rows(input_path)
    clean = prepare(rows)
    if not clean:
        raise RuntimeError("No valid popular/unpopular rows in input.")

    result = compute_contribution(clean)
    out_dir = resolve_output_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_csv(result, out_dir / "contrib.csv")
    plot_contribution_bar(result, out_dir / "contrib.png")
    plot_group_means(result, out_dir / "means.png")

    print(f"Rows used: {len(clean)}")
    print(f"Saved: {out_dir / 'contrib.csv'}")
    print(f"Saved: {out_dir / 'contrib.png'}")
    print(f"Saved: {out_dir / 'means.png'}")
    print("Top features by contribution:")
    for row in result:
        print(
            f"  {row['feature']}: contrib={row['contribution_0_1']:.3f}, "
            f"r={row['point_biserial_r']:.3f}, diff={row['diff_popular_minus_unpopular']:.3f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
