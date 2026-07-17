#!/usr/bin/env python3
"""Advanced statistical analysis for popular vs unpopular comments.

What this script does:
1) QA/validity checks:
   - missing values
   - label consistency checks
   - like skew/outlier diagnostics
   - visual-score range checks
2) Statistical tests with effect sizes:
   - Mann-Whitney U for numeric features
   - Cliff's delta and Cohen's d for numeric effect size
   - Chi-square for categorical features
   - Cramer's V for categorical effect size
   - Fisher exact (when contingency table is 2x2)
3) Exports analysis tables + JSON summary for reporting and plotting.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None

VISUAL_FEATURES = [
    "emotional_intensity",
    "positivity",
    "humor_strength",
    "meme_strength",
    "text_overlay_density",
    "controversy_trigger",
]

CORE_CATEGORICAL_FEATURES = [
    "comment_type",
    "raw_sentiment",
    "clip_sentiment",
]

MANDATORY_FIELDS = [
    "id",
    "post_id",
    "group",
    "text",
    "likes",
    "language",
    "raw_sentiment",
    "comment_type",
]

IMAGE_COMMENT_TYPES = {"mixed", "meme_image"}
PHOTO_ONLY_TEXT_PLACEHOLDER = "[PHOTO_ONLY]"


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


def load_rows(path: Path) -> List[Dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("data", [])
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []
    if not isinstance(rows, list):
        raise ValueError("Dataset JSON must be list or object with key 'data'.")
    return rows


def load_photo_annotations(path: Path) -> List[Dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("annotations", [])
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []
    if not isinstance(rows, list):
        raise ValueError("Photo score JSON must be list or object with key 'annotations'.")
    return rows


def normalize_group(raw_group: object) -> str:
    text = str(raw_group or "").strip().lower()
    if "unpopular" in text:
        return "unpopular"
    if "popular" in text:
        return "popular"
    return "other"


def as_float(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_log1p(value: Optional[float]) -> Optional[float]:
    if value is None or value < 0:
        return None
    return math.log1p(value)


def rankdata(values: Sequence[float]) -> List[float]:
    """Average ranks for ties, 1-indexed."""
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def mann_whitney_fallback(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Mann-Whitney U with normal approximation and tie correction."""
    n1 = len(x)
    n2 = len(y)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    combined = list(x) + list(y)
    ranks = rankdata(combined)
    r1 = sum(ranks[:n1])
    u1 = r1 - (n1 * (n1 + 1) / 2.0)
    mean_u = n1 * n2 / 2.0

    counts = Counter(combined)
    n = n1 + n2
    tie_correction = sum(c**3 - c for c in counts.values())
    if n > 1:
        var_u = (n1 * n2 / 12.0) * ((n + 1) - tie_correction / (n * (n - 1)))
    else:
        var_u = 0.0
    if var_u <= 0:
        return u1, 1.0

    correction = 0.5 if u1 > mean_u else -0.5
    z = (u1 - mean_u - correction) / math.sqrt(var_u)
    p_value = 2.0 * normal_sf(abs(z))
    return u1, max(0.0, min(1.0, p_value))


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    n1 = len(x)
    n2 = len(y)
    if n1 == 0 or n2 == 0:
        return 0.0
    greater = 0
    lower = 0
    for xv in x:
        for yv in y:
            if xv > yv:
                greater += 1
            elif xv < yv:
                lower += 1
    return (greater - lower) / (n1 * n2)


def variance(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / (n - 1)


def cohens_d(x: Sequence[float], y: Sequence[float]) -> float:
    n1 = len(x)
    n2 = len(y)
    if n1 < 2 or n2 < 2:
        return 0.0
    v1 = variance(x)
    v2 = variance(y)
    pooled_num = (n1 - 1) * v1 + (n2 - 1) * v2
    pooled_den = n1 + n2 - 2
    if pooled_den <= 0:
        return 0.0
    pooled_sd = math.sqrt(pooled_num / pooled_den) if pooled_num > 0 else 0.0
    if pooled_sd == 0:
        return 0.0
    return (mean(x) - mean(y)) / pooled_sd


def chi_square_stat(contingency: Sequence[Sequence[int]]) -> Tuple[float, int]:
    rows = len(contingency)
    cols = len(contingency[0]) if rows else 0
    if rows == 0 or cols == 0:
        return 0.0, 0
    row_sums = [sum(row) for row in contingency]
    col_sums = [sum(contingency[r][c] for r in range(rows)) for c in range(cols)]
    n = sum(row_sums)
    if n == 0:
        return 0.0, 0
    chi2 = 0.0
    for r in range(rows):
        for c in range(cols):
            expected = row_sums[r] * col_sums[c] / n
            if expected > 0:
                obs = contingency[r][c]
                chi2 += ((obs - expected) ** 2) / expected
    dof = (rows - 1) * (cols - 1)
    return chi2, dof


def fisher_exact_2x2_fallback(table: Sequence[Sequence[int]]) -> Tuple[float, float]:
    a, b = table[0]
    c, d = table[1]
    row1 = a + b
    row2 = c + d
    col1 = a + c
    col2 = b + d
    n = row1 + row2

    def prob(x: int) -> float:
        return (
            math.comb(col1, x)
            * math.comb(col2, row1 - x)
            / math.comb(n, row1)
        )

    lo = max(0, col1 - row2)
    hi = min(col1, row1)
    obs_p = prob(a)
    p_two_sided = 0.0
    for x in range(lo, hi + 1):
        px = prob(x)
        if px <= obs_p + 1e-12:
            p_two_sided += px

    if b * c == 0:
        odds_ratio = float("inf") if a * d > 0 else 0.0
    else:
        odds_ratio = (a * d) / (b * c)
    return odds_ratio, min(1.0, p_two_sided)


def chi_square_pvalue_permutation(
    contingency: Sequence[Sequence[int]],
    *,
    permutations: int,
    seed: int,
) -> float:
    """Permutation p-value for chi-square when scipy is unavailable."""
    rows = len(contingency)
    cols = len(contingency[0]) if rows else 0
    if rows != 2 or cols == 0:
        return 1.0
    obs_stat, _ = chi_square_stat(contingency)

    categories: List[int] = []
    groups: List[int] = []
    for r, row in enumerate(contingency):
        for c, count in enumerate(row):
            for _ in range(int(count)):
                categories.append(c)
                groups.append(r)

    rnd = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        shuffled = groups[:]
        rnd.shuffle(shuffled)
        sim = [[0] * cols for _ in range(2)]
        for g, c in zip(shuffled, categories):
            sim[g][c] += 1
        stat, _ = chi_square_stat(sim)
        if stat >= obs_stat - 1e-12:
            extreme += 1
    return (extreme + 1) / (permutations + 1)


def cramer_v(chi2: float, contingency: Sequence[Sequence[int]]) -> float:
    rows = len(contingency)
    cols = len(contingency[0]) if rows else 0
    n = sum(sum(r) for r in contingency) if rows else 0
    if n == 0 or rows < 2 or cols < 2:
        return 0.0
    denom = n * min(rows - 1, cols - 1)
    if denom <= 0:
        return 0.0
    return math.sqrt(max(0.0, chi2) / denom)


def bh_fdr(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None]
    m = len(indexed)
    out: List[Optional[float]] = [None] * len(p_values)
    if m == 0:
        return out

    indexed.sort(key=lambda x: x[1])  # type: ignore[arg-type]
    adjusted = [0.0] * m
    for rank, (_, p) in enumerate(indexed, start=1):
        adjusted[rank - 1] = min(1.0, (p * m) / rank)  # type: ignore[operator]

    for i in range(m - 2, -1, -1):
        adjusted[i] = min(adjusted[i], adjusted[i + 1])

    for (orig_idx, _), q in zip(indexed, adjusted):
        out[orig_idx] = q
    return out


def flatten_value(value: object) -> str:
    if value is None:
        return "MISSING"
    text = str(value).strip()
    return text if text else "MISSING"


def is_blank_text(value: object) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and not value.strip()


def build_base_records(rows: Sequence[Dict]) -> List[Dict]:
    out = []
    for idx, row in enumerate(rows):
        group = normalize_group(row.get("group"))
        likes_raw = as_float(row.get("likes"))
        likes_was_missing = likes_raw is None
        likes = 0.0 if likes_was_missing else likes_raw
        text_was_missing = is_blank_text(row.get("text"))
        text_value = PHOTO_ONLY_TEXT_PLACEHOLDER if text_was_missing else str(row.get("text"))
        out.append(
            {
                "row_index": idx,
                "id": row.get("id"),
                "post_id": row.get("post_id"),
                "group": group,
                "text": text_value,
                "likes": likes,
                "likes_log1p": safe_log1p(likes),
                "language": flatten_value(row.get("language")),
                "raw_sentiment": flatten_value(row.get("raw_sentiment")).lower(),
                "comment_type": flatten_value(row.get("comment_type")).lower(),
                "image_reply": row.get("image_reply"),
                "clip_sentiment": flatten_value(row.get("clip_sentiment")).lower(),
                "likes_was_missing": likes_was_missing,
                "text_was_missing": text_was_missing,
                "is_photo_only_comment": text_was_missing,
            }
        )
    return out


def parse_source_row_index(row: Dict) -> Optional[int]:
    idx = row.get("source_row_index")
    if isinstance(idx, int):
        return idx
    if isinstance(idx, str) and idx.isdigit():
        return int(idx)
    input_id = str(row.get("input_id", ""))
    if input_id.startswith("row_"):
        tail = input_id[4:]
        if tail.isdigit():
            return int(tail)
    return None


def merge_photo_records(dataset_rows: Sequence[Dict], photo_rows: Sequence[Dict]) -> Tuple[List[Dict], Dict[str, int]]:
    by_id = {}
    for rec in dataset_rows:
        rec_id = rec.get("id")
        if rec_id:
            by_id[str(rec_id)] = rec

    merged = []
    resolved_by_index = 0
    resolved_by_id = 0
    unresolved = 0

    for row in photo_rows:
        base = None
        idx = parse_source_row_index(row)
        if idx is not None and 0 <= idx < len(dataset_rows):
            base = dataset_rows[idx]
            resolved_by_index += 1
        else:
            cid = row.get("comment_id")
            if cid is not None and str(cid) in by_id:
                base = by_id[str(cid)]
                resolved_by_id += 1
            else:
                unresolved += 1
                continue

        group = normalize_group(row.get("group")) if row.get("group") else base["group"]
        item = {
            "input_id": row.get("input_id"),
            "row_index": base["row_index"],
            "id": base["id"],
            "post_id": base["post_id"],
            "group": group,
            "likes": base["likes"],
            "likes_log1p": base["likes_log1p"],
        }
        ok = True
        for feature in VISUAL_FEATURES:
            val = as_float(row.get(feature))
            if val is None:
                ok = False
                break
            item[feature] = val
        if ok:
            merged.append(item)

    coverage = {
        "photo_rows_total": len(photo_rows),
        "photo_rows_merged": len(merged),
        "resolved_by_index": resolved_by_index,
        "resolved_by_comment_id": resolved_by_id,
        "unresolved": unresolved,
    }
    return merged, coverage


def numeric_summary(values: Sequence[float]) -> Dict[str, float]:
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 0:
        return {"n": 0}

    def percentile(p: float) -> float:
        if n == 1:
            return sorted_vals[0]
        pos = (n - 1) * p
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return sorted_vals[lo]
        frac = pos - lo
        return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac

    q1 = percentile(0.25)
    q3 = percentile(0.75)
    iqr = q3 - q1
    return {
        "n": float(n),
        "mean": mean(sorted_vals),
        "median": median(sorted_vals),
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
        "std": math.sqrt(variance(sorted_vals)) if n >= 2 else 0.0,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "p90": percentile(0.90),
        "p95": percentile(0.95),
    }


def test_numeric_feature(
    feature: str,
    records: Sequence[Dict],
    *,
    source: str,
) -> Dict:
    pop = [r[feature] for r in records if r["group"] == "popular" and isinstance(r.get(feature), (int, float))]
    unp = [r[feature] for r in records if r["group"] == "unpopular" and isinstance(r.get(feature), (int, float))]

    if not pop or not unp:
        return {
            "source": source,
            "feature": feature,
            "n_popular": len(pop),
            "n_unpopular": len(unp),
            "mean_popular": None,
            "mean_unpopular": None,
            "median_popular": None,
            "median_unpopular": None,
            "mannwhitney_u": None,
            "p_value": None,
            "cliffs_delta": None,
            "cohens_d": None,
            "effect_direction": "unknown",
        }

    if scipy_stats is not None:
        u_stat, p_value = scipy_stats.mannwhitneyu(pop, unp, alternative="two-sided", method="auto")
    else:
        u_stat, p_value = mann_whitney_fallback(pop, unp)

    delta = cliffs_delta(pop, unp)
    d = cohens_d(pop, unp)
    direction = "popular>unpopular" if delta > 0 else ("popular<unpopular" if delta < 0 else "equal")
    return {
        "source": source,
        "feature": feature,
        "n_popular": len(pop),
        "n_unpopular": len(unp),
        "mean_popular": mean(pop),
        "mean_unpopular": mean(unp),
        "median_popular": median(pop),
        "median_unpopular": median(unp),
        "mannwhitney_u": float(u_stat),
        "p_value": float(p_value),
        "cliffs_delta": float(delta),
        "cohens_d": float(d),
        "effect_direction": direction,
    }


def build_contingency(records: Sequence[Dict], feature: str) -> Tuple[List[List[int]], List[str]]:
    pop_counter = Counter()
    unp_counter = Counter()
    for row in records:
        group = row["group"]
        if group not in {"popular", "unpopular"}:
            continue
        value = flatten_value(row.get(feature)).lower()
        if group == "popular":
            pop_counter[value] += 1
        else:
            unp_counter[value] += 1
    categories = sorted(set(pop_counter) | set(unp_counter))
    contingency = [
        [pop_counter[c] for c in categories],
        [unp_counter[c] for c in categories],
    ]
    return contingency, categories


def test_categorical_feature(
    feature: str,
    records: Sequence[Dict],
    *,
    permutations: int,
    seed: int,
) -> Dict:
    contingency, categories = build_contingency(records, feature)
    non_empty = sum(sum(r) for r in contingency)
    if non_empty == 0 or len(categories) < 2:
        return {
            "feature": feature,
            "n_categories": len(categories),
            "n_total": non_empty,
            "chi2": None,
            "dof": None,
            "p_value": None,
            "cramers_v": None,
            "fisher_odds_ratio": None,
            "fisher_p_value": None,
            "categories": categories,
        }

    if scipy_stats is not None:
        chi2, p_value, dof, _ = scipy_stats.chi2_contingency(contingency, correction=False)
    else:
        chi2, dof = chi_square_stat(contingency)
        p_value = chi_square_pvalue_permutation(
            contingency,
            permutations=permutations,
            seed=seed + hash(feature) % 100000,
        )

    fisher_or = None
    fisher_p = None
    if len(contingency) == 2 and len(contingency[0]) == 2:
        table_2x2 = contingency
        if scipy_stats is not None:
            fisher_or, fisher_p = scipy_stats.fisher_exact(table_2x2, alternative="two-sided")
        else:
            fisher_or, fisher_p = fisher_exact_2x2_fallback(table_2x2)

    return {
        "feature": feature,
        "n_categories": len(categories),
        "n_total": non_empty,
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "cramers_v": float(cramer_v(chi2, contingency)),
        "fisher_odds_ratio": None if fisher_or is None else float(fisher_or),
        "fisher_p_value": None if fisher_p is None else float(fisher_p),
        "categories": categories,
        "contingency": contingency,
    }


def run_qa(
    raw_rows: Sequence[Dict],
    base_records: Sequence[Dict],
    photo_records: Sequence[Dict],
    merge_coverage: Dict[str, int],
) -> Dict:
    total = len(raw_rows)
    missing_counts = {}
    for field in MANDATORY_FIELDS:
        missing = 0
        for row in raw_rows:
            value = row.get(field)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing += 1
        if field in {"likes", "text"}:
            # Business rule: blank likes => 0 likes, blank text => photo-only comment.
            missing_counts[field] = 0
        else:
            missing_counts[field] = missing

    groups = Counter(rec["group"] for rec in base_records)
    likes_values = [rec["likes"] for rec in base_records if isinstance(rec.get("likes"), (int, float))]
    likes_missing = sum(1 for rec in base_records if rec.get("likes") is None)
    likes_zero_imputed_count = sum(1 for rec in base_records if rec.get("likes_was_missing"))
    photo_only_comment_count = sum(1 for rec in base_records if rec.get("is_photo_only_comment"))

    likes_stats = numeric_summary(likes_values)
    q1 = likes_stats.get("q1", 0.0)
    q3 = likes_stats.get("q3", 0.0)
    iqr = likes_stats.get("iqr", 0.0)
    upper = q3 + 1.5 * iqr
    lower = q1 - 1.5 * iqr
    outlier_count = sum(1 for v in likes_values if v > upper or v < lower)

    image_type_without_image = sum(
        1
        for rec in base_records
        if rec["comment_type"] in IMAGE_COMMENT_TYPES
        and not rec.get("image_reply")
        and not rec.get("is_photo_only_comment")
    )
    image_reply_with_non_image_type = sum(
        1
        for rec in base_records
        if rec.get("image_reply") and rec["comment_type"] not in IMAGE_COMMENT_TYPES
    )

    score_range_violations = 0
    for row in photo_records:
        for feature in VISUAL_FEATURES:
            val = as_float(row.get(feature))
            if val is None or val < 0.0 or val > 1.0:
                score_range_violations += 1

    median_like = likes_stats.get("median", 0.0) or 0.0
    max_like = likes_stats.get("max", 0.0) or 0.0
    skew_ratio = (max_like / median_like) if median_like > 0 else float("inf")

    return {
        "total_rows": total,
        "missing_counts": missing_counts,
        "group_distribution": dict(groups),
        "likes_missing_count": likes_missing,
        "likes_imputed_as_zero_count": likes_zero_imputed_count,
        "photo_only_comment_count": photo_only_comment_count,
        "likes_summary": likes_stats,
        "likes_outliers_iqr_count": outlier_count,
        "likes_outliers_iqr_bounds": {"lower": lower, "upper": upper},
        "likes_max_to_median_ratio": skew_ratio,
        "image_comment_type_without_image_reply": image_type_without_image,
        "image_reply_with_non_image_type": image_reply_with_non_image_type,
        "photo_score_range_violations": score_range_violations,
        "photo_merge_coverage": merge_coverage,
        "warnings": [
            "likes are heavily right-skewed; prefer log1p(likes) or median/IQR reporting"
            if skew_ratio >= 20
            else "likes skew ratio is moderate",
            f"{likes_zero_imputed_count} likes were blank and interpreted as 0"
            if likes_zero_imputed_count > 0
            else "no blank likes to impute",
            f"{photo_only_comment_count} comments have blank text and are treated as photo-only"
            if photo_only_comment_count > 0
            else "no photo-only comments detected",
            "score range violations found in photo features"
            if score_range_violations > 0
            else "photo feature values are inside [0,1]",
        ],
    }


def stratified_manual_sample(records: Sequence[Dict], sample_size: int, seed: int) -> List[Dict]:
    rnd = random.Random(seed)
    popular = [r for r in records if r["group"] == "popular"]
    unpopular = [r for r in records if r["group"] == "unpopular"]
    if sample_size <= 0:
        return []

    n_pop = min(len(popular), sample_size // 2)
    n_unp = min(len(unpopular), sample_size - n_pop)
    if n_pop + n_unp < sample_size:
        remain = sample_size - (n_pop + n_unp)
        pool = [r for r in records if r["group"] in {"popular", "unpopular"} and r not in popular[:n_pop] and r not in unpopular[:n_unp]]
        extra = rnd.sample(pool, min(remain, len(pool)))
    else:
        extra = []

    sample = []
    if n_pop > 0:
        sample.extend(rnd.sample(popular, n_pop))
    if n_unp > 0:
        sample.extend(rnd.sample(unpopular, n_unp))
    sample.extend(extra)
    rnd.shuffle(sample)
    return sample


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(description="Advanced statistical analysis + QA checks.")
    parser.add_argument("--dataset", default="dataset_zero_shot_clipl.json", help="Dataset JSON path.")
    parser.add_argument("--photo-scores", default="features/photo_scores.json", help="Photo score JSON path.")
    parser.add_argument("--out-dir", default="statistics/advanced_stats", help="Output folder.")
    parser.add_argument("--sample-size", type=int, default=30, help="Manual validation sample size.")
    parser.add_argument(
        "--chi2-permutations",
        type=int,
        default=5000,
        help="Permutation count for chi-square p-value fallback when scipy is unavailable.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    root = project_root()
    dataset_path = resolve_existing_path(args.dataset, root, "dataset")
    photo_path = resolve_existing_path(args.photo_scores, root, "photo_scores")
    out_dir = resolve_output_path(args.out_dir, root)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = load_rows(dataset_path)
    base_records = build_base_records(raw_rows)
    base_records = [r for r in base_records if r["group"] in {"popular", "unpopular"}]

    photo_annotations = load_photo_annotations(photo_path)
    photo_records, merge_coverage = merge_photo_records(base_records, photo_annotations)

    qa_report = run_qa(raw_rows, base_records, photo_records, merge_coverage)

    numeric_results: List[Dict] = []
    numeric_results.append(test_numeric_feature("likes", base_records, source="dataset"))
    numeric_results.append(test_numeric_feature("likes_log1p", base_records, source="dataset"))
    for feature in VISUAL_FEATURES:
        numeric_results.append(test_numeric_feature(feature, photo_records, source="photo_scores"))

    categorical_results: List[Dict] = []
    for feature in CORE_CATEGORICAL_FEATURES:
        categorical_results.append(
            test_categorical_feature(
                feature,
                base_records,
                permutations=args.chi2_permutations,
                seed=args.seed,
            )
        )

    all_p = [r.get("p_value") for r in numeric_results] + [r.get("p_value") for r in categorical_results]
    all_q = bh_fdr(all_p)
    n_num = len(numeric_results)
    for i, row in enumerate(numeric_results):
        row["q_value_fdr_bh"] = all_q[i]
    for j, row in enumerate(categorical_results):
        row["q_value_fdr_bh"] = all_q[n_num + j]

    manual_sample = stratified_manual_sample(base_records, args.sample_size, args.seed)
    manual_sample_rows = [
        {
            "row_index": r["row_index"],
            "id": r["id"],
            "post_id": r["post_id"],
            "group": r["group"],
            "comment_type": r["comment_type"],
            "raw_sentiment": r["raw_sentiment"],
            "clip_sentiment": r["clip_sentiment"],
            "likes": r["likes"],
            "language": r["language"],
            "text": r["text"],
        }
        for r in manual_sample
    ]

    results = {
        "meta": {
            "dataset": str(dataset_path),
            "photo_scores": str(photo_path),
            "rows_dataset_total": len(raw_rows),
            "rows_dataset_used": len(base_records),
            "rows_photo_scores_used": len(photo_records),
            "scipy_available": scipy_stats is not None,
            "chi2_permutations_fallback": args.chi2_permutations,
        },
        "qa_report": qa_report,
        "numeric_tests": numeric_results,
        "categorical_tests": categorical_results,
    }

    (out_dir / "analysis_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "qa_report.json").write_text(
        json.dumps(qa_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    write_csv(
        out_dir / "numeric_tests.csv",
        numeric_results,
        fieldnames=[
            "source",
            "feature",
            "n_popular",
            "n_unpopular",
            "mean_popular",
            "mean_unpopular",
            "median_popular",
            "median_unpopular",
            "mannwhitney_u",
            "p_value",
            "q_value_fdr_bh",
            "cliffs_delta",
            "cohens_d",
            "effect_direction",
        ],
    )

    write_csv(
        out_dir / "categorical_tests.csv",
        categorical_results,
        fieldnames=[
            "feature",
            "n_categories",
            "n_total",
            "chi2",
            "dof",
            "p_value",
            "q_value_fdr_bh",
            "cramers_v",
            "fisher_odds_ratio",
            "fisher_p_value",
        ],
    )

    write_csv(
        out_dir / "qa_manual_sample.csv",
        manual_sample_rows,
        fieldnames=[
            "row_index",
            "id",
            "post_id",
            "group",
            "comment_type",
            "raw_sentiment",
            "clip_sentiment",
            "likes",
            "language",
            "text",
        ],
    )

    print(f"Saved: {out_dir / 'analysis_results.json'}")
    print(f"Saved: {out_dir / 'numeric_tests.csv'}")
    print(f"Saved: {out_dir / 'categorical_tests.csv'}")
    print(f"Saved: {out_dir / 'qa_report.json'}")
    print(f"Saved: {out_dir / 'qa_manual_sample.csv'}")
    print(f"Scipy available: {scipy_stats is not None}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
