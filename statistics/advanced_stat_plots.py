#!/usr/bin/env python3
"""Plot advanced statistics outputs for final presentation."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_group(raw_group: object) -> str:
    text = str(raw_group or "").strip().lower()
    if "unpopular" in text:
        return "unpopular"
    if "popular" in text:
        return "popular"
    return "other"


def as_float(value: object):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_dataset_rows(path: Path) -> List[Dict]:
    payload = load_json(path)
    if isinstance(payload, dict):
        rows = payload.get("data", [])
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []
    if not isinstance(rows, list):
        raise ValueError("Dataset JSON must be list or object with key 'data'.")
    return rows


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_existing_path(raw: str, root: Path, label: str) -> Path:
    p = Path(raw)
    candidates: List[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.extend(
            [
                (Path.cwd() / p).resolve(),
                (root / p).resolve(),
                (Path(__file__).resolve().parent / p).resolve(),
            ]
        )
    for c in candidates:
        if c.exists():
            return c
    candidate_text = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"{label} not found. Tried: {candidate_text}")


def resolve_output_path(raw: str, root: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    cwd_candidate = (Path.cwd() / p).resolve()
    if cwd_candidate.parent.exists():
        return cwd_candidate
    root_candidate = (root / p).resolve()
    if root_candidate.parent.exists():
        return root_candidate
    return cwd_candidate


def likes_by_group(rows: Sequence[Dict]) -> Dict[str, List[float]]:
    out = {"popular": [], "unpopular": []}
    for row in rows:
        group = normalize_group(row.get("group"))
        if group not in out:
            continue
        likes = as_float(row.get("likes"))
        if likes is not None and likes >= 0:
            out[group].append(likes)
    return out


def plot_likes_distribution(rows: Sequence[Dict], out_path: Path, dpi: int) -> None:
    values = likes_by_group(rows)
    pop = values["popular"]
    unp = values["unpopular"]
    pop_log = [math.log1p(v) for v in pop]
    unp_log = [math.log1p(v) for v in unp]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].boxplot([pop, unp], tick_labels=["popular", "unpopular"], showfliers=True)
    axes[0].set_title("Likes (raw)")
    axes[0].set_ylabel("Likes")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].boxplot([pop_log, unp_log], tick_labels=["popular", "unpopular"], showfliers=True)
    axes[1].set_title("Likes (log1p)")
    axes[1].set_ylabel("log1p(Likes)")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Likes Distribution by Group")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_numeric_effect_sizes(analysis: Dict, out_path: Path, dpi: int) -> None:
    rows = analysis.get("numeric_tests", [])
    if not isinstance(rows, list):
        rows = []
    labels = []
    values = []
    pvals = []
    for row in rows:
        feature = str(row.get("feature", ""))
        source = str(row.get("source", ""))
        delta = row.get("cliffs_delta")
        p = row.get("p_value")
        if delta is None:
            continue
        labels.append(f"{feature} ({source})")
        values.append(float(delta))
        pvals.append(p)

    order = sorted(range(len(values)), key=lambda i: abs(values[i]), reverse=True)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    pvals = [pvals[i] for i in order]
    colors = ["#1f77b4" if v >= 0 else "#d62728" for v in values]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(labels, values, color=colors, alpha=0.9)
    ax.axvline(0, color="black", linewidth=1)
    ax.invert_yaxis()
    ax.set_xlabel("Cliff's delta (popular - unpopular)")
    ax.set_title("Numeric Effect Sizes")
    ax.grid(axis="x", alpha=0.25)

    for bar, p in zip(bars, pvals):
        x = bar.get_width()
        txt = "p=n/a" if p is None else f"p={float(p):.3g}"
        shift = 0.02 if x >= 0 else -0.02
        ha = "left" if x >= 0 else "right"
        ax.text(x + shift, bar.get_y() + bar.get_height() / 2, txt, va="center", ha=ha, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_pvalue_overview(analysis: Dict, out_path: Path, dpi: int) -> None:
    numeric = analysis.get("numeric_tests", [])
    categ = analysis.get("categorical_tests", [])
    rows = []

    for row in numeric if isinstance(numeric, list) else []:
        p = row.get("p_value")
        if p is None:
            continue
        name = f"{row.get('feature')} ({row.get('source')})"
        rows.append((name, float(p)))
    for row in categ if isinstance(categ, list) else []:
        p = row.get("p_value")
        if p is None:
            continue
        name = f"{row.get('feature')} (categorical)"
        rows.append((name, float(p)))

    rows.sort(key=lambda x: x[1])
    labels = [r[0] for r in rows]
    vals = [max(r[1], 1e-12) for r in rows]
    neglog = [-math.log10(v) for v in vals]
    colors = ["#2ca02c" if v < 0.05 else "#7f7f7f" for v in vals]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(labels, neglog, color=colors, alpha=0.9)
    ax.invert_yaxis()
    threshold = -math.log10(0.05)
    ax.axvline(threshold, linestyle="--", color="#d62728", linewidth=1, label="p=0.05")
    ax.set_xlabel("-log10(p-value)")
    ax.set_title("Significance Overview")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_categorical_distribution(rows: Sequence[Dict], feature: str, out_path: Path, dpi: int) -> None:
    pop = Counter()
    unp = Counter()
    for row in rows:
        group = normalize_group(row.get("group"))
        if group not in {"popular", "unpopular"}:
            continue
        value = str(row.get(feature, "MISSING")).strip().lower() or "MISSING"
        if group == "popular":
            pop[value] += 1
        else:
            unp[value] += 1

    categories = sorted(set(pop) | set(unp))
    pop_total = sum(pop.values()) or 1
    unp_total = sum(unp.values()) or 1
    pop_share = [pop[c] / pop_total for c in categories]
    unp_share = [unp[c] / unp_total for c in categories]

    x = list(range(len(categories)))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar([i - w / 2 for i in x], pop_share, width=w, label="popular", color="#1f77b4")
    ax.bar([i + w / 2 for i in x], unp_share, width=w, label="unpopular", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share")
    ax.set_title(f"Distribution of {feature} by Group")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build advanced statistical plots.")
    parser.add_argument("--dataset", default="dataset_zero_shot_clipl.json", help="Dataset JSON path.")
    parser.add_argument(
        "--analysis-json",
        default="statistics/advanced_stats/analysis_results.json",
        help="Output JSON from advanced_stat_analysis.py",
    )
    parser.add_argument("--out-dir", default="statistics/advanced_stats/plots", help="Output plot directory.")
    parser.add_argument("--dpi", type=int, default=180, help="Image DPI.")
    args = parser.parse_args()

    if plt is None:
        raise RuntimeError("matplotlib is not installed. Install with: pip install matplotlib")

    root = project_root()
    dataset_path = resolve_existing_path(args.dataset, root, "dataset")
    analysis_path = resolve_existing_path(args.analysis_json, root, "analysis_json")
    out_dir = resolve_output_path(args.out_dir, root)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_dataset_rows(dataset_path)
    analysis = load_json(analysis_path)

    plot_likes_distribution(rows, out_dir / "likes_distribution.png", args.dpi)
    plot_numeric_effect_sizes(analysis, out_dir / "numeric_effect_sizes.png", args.dpi)
    plot_pvalue_overview(analysis, out_dir / "pvalue_overview.png", args.dpi)
    plot_categorical_distribution(rows, "comment_type", out_dir / "comment_type_distribution.png", args.dpi)
    plot_categorical_distribution(rows, "raw_sentiment", out_dir / "raw_sentiment_distribution.png", args.dpi)

    print(f"Saved: {out_dir / 'likes_distribution.png'}")
    print(f"Saved: {out_dir / 'numeric_effect_sizes.png'}")
    print(f"Saved: {out_dir / 'pvalue_overview.png'}")
    print(f"Saved: {out_dir / 'comment_type_distribution.png'}")
    print(f"Saved: {out_dir / 'raw_sentiment_distribution.png'}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
