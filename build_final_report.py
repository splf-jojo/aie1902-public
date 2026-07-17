#!/usr/bin/env python3
"""Build Final_Report.pdf from project artifacts."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np
except Exception:
    np = None

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
BODY_FONT = "Times-Roman"
BOLD_FONT = "Times-Bold"
ITALIC_FONT = "Times-Italic"


def setup_fonts() -> None:
    """Prefer Computer Modern fonts (same family as sample PDF)."""
    global BODY_FONT, BOLD_FONT
    try:
        import matplotlib

        font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        cmr = font_dir / "cmr10.ttf"
        cmb = font_dir / "cmb10.ttf"
        if cmr.exists() and cmb.exists():
            pdfmetrics.registerFont(TTFont("CMR10", str(cmr)))
            pdfmetrics.registerFont(TTFont("CMB10", str(cmb)))
            BODY_FONT = "CMR10"
            BOLD_FONT = "CMB10"
    except Exception:
        pass


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: object) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value: object, digits: int = 4) -> str:
    num = to_float(value)
    if num is None:
        return "n/a"
    return f"{num:.{digits}f}"


def find_row(rows: Iterable[Dict], key: str, value: str) -> Optional[Dict]:
    for row in rows:
        if str(row.get(key)) == value:
            return row
    return None


def normalize_group(raw_group: object) -> str:
    text = str(raw_group or "").strip().lower()
    if "unpopular" in text:
        return "unpopular"
    if "popular" in text:
        return "popular"
    return "other"


def significance_label(row: Dict) -> str:
    q = to_float(row.get("q_value_fdr_bh"))
    p = to_float(row.get("p_value"))
    if q is not None and q < 0.05:
        return "Significant after FDR"
    if p is not None and p < 0.05:
        return "Nominal only (fails FDR)"
    return "Not significant"


def tone_bucket(value: object, *, source: str) -> str:
    text = str(value or "").strip().lower()
    if source == "text":
        if text == "positive":
            return "positive"
        if text == "negative":
            return "negative"
        if text in {"neutral", "reaction"}:
            return "neutral"
        if text == "humor":
            return "positive"
        return "unknown"
    if source == "image":
        if text == "positive":
            return "positive"
        if text == "negative":
            return "negative"
        if text == "neutral":
            return "neutral"
        if text == "humor":
            return "positive"
        return "unknown"
    return "unknown"


def compute_alignment_stats(dataset_rows: List[Dict]) -> Dict:
    order = ["aligned", "mixed", "contradictory"]
    by_group = {
        "popular": Counter({k: 0 for k in order}),
        "unpopular": Counter({k: 0 for k in order}),
    }
    total_used = 0
    for row in dataset_rows:
        group = normalize_group(row.get("group"))
        if group not in by_group:
            continue
        text_tone = tone_bucket(row.get("raw_sentiment"), source="text")
        image_tone = tone_bucket(row.get("clip_sentiment"), source="image")
        if text_tone == "unknown" or image_tone == "unknown":
            continue
        total_used += 1
        if text_tone == image_tone:
            label = "aligned"
        elif text_tone == "neutral" or image_tone == "neutral":
            label = "mixed"
        else:
            label = "contradictory"
        by_group[group][label] += 1

    contingency = [
        [by_group["popular"][k] for k in order],
        [by_group["unpopular"][k] for k in order],
    ]
    p_value = None
    chi2 = None
    cramers_v = None
    n_total = sum(sum(row) for row in contingency)
    if n_total > 0 and scipy_stats is not None:
        chi2, _, _, _ = scipy_stats.chi2_contingency(contingency)
        p_value = float(scipy_stats.chi2.sf(chi2, df=2))
        cramers_v = math.sqrt(chi2 / (n_total * 1.0))

    group_totals = {
        "popular": sum(by_group["popular"].values()) or 1,
        "unpopular": sum(by_group["unpopular"].values()) or 1,
    }
    aligned_rates = {
        "popular": by_group["popular"]["aligned"] / group_totals["popular"],
        "unpopular": by_group["unpopular"]["aligned"] / group_totals["unpopular"],
    }
    return {
        "labels": order,
        "by_group": by_group,
        "contingency": contingency,
        "chi2": chi2,
        "p_value": p_value,
        "cramers_v": cramers_v,
        "n_total": n_total,
        "aligned_rates": aligned_rates,
        "total_used": total_used,
    }


def compute_photo_regression(photo_annotations: List[Dict]) -> Optional[Dict]:
    if np is None:
        return None

    features = [
        "group_popular",
        "emotional_intensity",
        "positivity",
        "humor_strength",
        "meme_strength",
        "text_overlay_density",
        "controversy_trigger",
    ]

    rows: List[Tuple[List[float], float]] = []
    for row in photo_annotations:
        if not isinstance(row, dict):
            continue
        group_norm = normalize_group(row.get("group"))
        if group_norm not in {"popular", "unpopular"}:
            continue
        likes = to_float(row.get("likes"))
        likes = 0.0 if likes is None or likes < 0 else likes

        vals = []
        ok = True
        for key in features[1:]:
            v = to_float(row.get(key))
            if v is None:
                ok = False
                break
            vals.append(v)
        if not ok:
            continue

        x_row = [1.0, 1.0 if group_norm == "popular" else 0.0] + vals
        y_val = float(np.log1p(likes))
        rows.append((x_row, y_val))

    if len(rows) < len(features) + 2:
        return None

    x = np.asarray([r[0] for r in rows], dtype=float)
    y = np.asarray([r[1] for r in rows], dtype=float)
    n = x.shape[0]
    p = x.shape[1]

    xtx = x.T @ x
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (x.T @ y)
    y_hat = x @ beta
    resid = y - y_hat
    sse = float(np.sum(resid**2))
    y_bar = float(np.mean(y))
    sst = float(np.sum((y - y_bar) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    dof_resid = n - p
    if dof_resid <= 0:
        return None

    sigma2 = sse / dof_resid
    cov_beta = sigma2 * xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov_beta), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_vals = np.where(se > 0, beta / se, 0.0)

    if scipy_stats is not None:
        p_vals = 2.0 * scipy_stats.t.sf(np.abs(t_vals), df=dof_resid)
    else:
        p_vals = np.full_like(t_vals, np.nan, dtype=float)

    k = p - 1
    if k > 0 and sse > 0:
        msr = (sst - sse) / k
        mse = sse / dof_resid
        f_stat = msr / mse if mse > 0 else float("nan")
        if scipy_stats is not None and not np.isnan(f_stat):
            f_p = float(scipy_stats.f.sf(f_stat, k, dof_resid))
        else:
            f_p = None
    else:
        f_stat = float("nan")
        f_p = None

    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / dof_resid if dof_resid > 0 else None

    names = [
        "Intercept",
        "Group (Popular=1)",
        "Emotional intensity",
        "Positivity",
        "Humor strength",
        "Meme strength",
        "Text overlay density",
        "Controversy trigger",
    ]
    rows_out = []
    for idx, name in enumerate(names):
        rows_out.append(
            {
                "variable": name,
                "beta": float(beta[idx]),
                "se": float(se[idx]),
                "t": float(t_vals[idx]),
                "p": None if np.isnan(p_vals[idx]) else float(p_vals[idx]),
            }
        )

    return {
        "n": n,
        "p": p,
        "dof_resid": dof_resid,
        "r2": r2,
        "adj_r2": adj_r2,
        "f_stat": None if np.isnan(f_stat) else float(f_stat),
        "f_p": f_p,
        "rows": rows_out,
    }


def add_figure(
    story: List,
    path: Path,
    caption: str,
    styles,
    *,
    max_width: float = 15.5 * cm,
    max_height: float = 6.2 * cm,
) -> None:
    if not path.exists():
        return
    img = RLImage(str(path))
    scale = min(max_width / img.drawWidth, max_height / img.drawHeight, 1.0)
    img.drawWidth *= scale
    img.drawHeight *= scale
    story.append(img)
    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph(caption, styles["Caption"]))
    story.append(Spacer(1, 0.35 * cm))


def add_figure_with_note(
    story: List,
    path: Path,
    caption: str,
    note: str,
    styles,
    *,
    max_width: float = 15.5 * cm,
    max_height: float = 6.2 * cm,
) -> None:
    add_figure(
        story,
        path,
        caption,
        styles,
        max_width=max_width,
        max_height=max_height,
    )
    story.append(Paragraph(note, styles["Normal"]))
    story.append(Spacer(1, 0.15 * cm))


def build_styles():
    styles = getSampleStyleSheet()
    styles["Title"].fontName = BOLD_FONT
    styles["Title"].fontSize = 16
    styles["Title"].leading = 19
    styles["Title"].alignment = 1
    styles["Title"].spaceAfter = 6

    styles["Heading1"].fontName = BOLD_FONT
    styles["Heading1"].fontSize = 12
    styles["Heading1"].leading = 14
    styles["Heading1"].spaceBefore = 8
    styles["Heading1"].spaceAfter = 5

    styles["Heading2"].fontName = BOLD_FONT
    styles["Heading2"].fontSize = 10.5
    styles["Heading2"].leading = 13
    styles["Heading2"].spaceBefore = 6
    styles["Heading2"].spaceAfter = 4

    styles["Normal"].fontName = BODY_FONT
    styles["Normal"].fontSize = 10
    styles["Normal"].leading = 13
    styles["Normal"].alignment = 4

    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["Normal"],
            fontName=BODY_FONT,
            fontSize=9,
            leading=11.5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["Normal"],
            fontName=BODY_FONT,
            fontSize=9,
            leading=11,
            alignment=1,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableCell",
            parent=styles["Normal"],
            fontName=BODY_FONT,
            fontSize=9,
            leading=11,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Author",
            parent=styles["Normal"],
            fontName=BODY_FONT,
            alignment=1,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ItalicInline",
            parent=styles["Normal"],
            fontName=ITALIC_FONT,
        )
    )
    return styles


def main() -> int:
    analysis = load_json(ROOT / "statistics" / "advanced_stats" / "analysis_results.json")
    qa_report = analysis["qa_report"]
    numeric_tests = analysis["numeric_tests"]
    categorical_tests = analysis["categorical_tests"]
    contrib_rows = load_csv_rows(ROOT / "features" / "plots" / "contrib.csv")
    dataset_payload = load_json(ROOT / "dataset_zero_shot_clipl.json")
    dataset = dataset_payload.get("data", []) if isinstance(dataset_payload, dict) else []
    photo_payload = load_json(ROOT / "features" / "photo_scores.json")
    if isinstance(photo_payload, dict):
        photo_annotations = photo_payload.get("annotations", [])
    elif isinstance(photo_payload, list):
        photo_annotations = photo_payload
    else:
        photo_annotations = []

    usable_rows = []
    for row in dataset:
        group = normalize_group(row.get("group"))
        if group == "unpopular":
            usable_rows.append(("unpopular", row))
        elif group == "popular":
            usable_rows.append(("popular", row))

    post_groups: Dict[str, str] = {}
    platform_by_post: Dict[str, str] = {}
    for group, row in usable_rows:
        pid = str(row.get("post_id"))
        post_groups[pid] = group
        platform_by_post[pid] = str(row.get("metadata", {}).get("platform", "Unknown"))

    post_group_counts = Counter(post_groups.values())
    platform_counts = Counter(platform_by_post.values())

    numeric_by_feature = {
        str(row.get("feature")): row for row in numeric_tests if isinstance(row, dict)
    }
    categorical_by_feature = {
        str(row.get("feature")): row for row in categorical_tests if isinstance(row, dict)
    }
    likes_row = numeric_by_feature.get("likes", {})
    likes_log_row = numeric_by_feature.get("likes_log1p", {})
    overlay_row = numeric_by_feature.get("text_overlay_density", {})

    def contingency_text(row: Dict, feature_name: str) -> str:
        categories = row.get("categories") or []
        contingency = row.get("contingency") or []
        if len(contingency) != 2 or not categories:
            return f"{feature_name}: counts unavailable."
        pop_counts = contingency[0]
        unp_counts = contingency[1]
        pop_text = ", ".join(
            f"{cat}={pop_counts[i]}" for i, cat in enumerate(categories)
        )
        unp_text = ", ".join(
            f"{cat}={unp_counts[i]}" for i, cat in enumerate(categories)
        )
        return f"{feature_name} counts - popular: {pop_text}; unpopular: {unp_text}."

    comment_type_text = contingency_text(
        categorical_by_feature.get("comment_type", {}), "comment_type"
    )
    raw_sentiment_text = contingency_text(
        categorical_by_feature.get("raw_sentiment", {}), "raw_sentiment"
    )
    clip_sentiment_text = contingency_text(
        categorical_by_feature.get("clip_sentiment", {}), "clip_sentiment"
    )

    alignment_stats = compute_alignment_stats(dataset)
    regression = compute_photo_regression(photo_annotations)

    setup_fonts()
    styles = build_styles()
    output_path = ROOT / "Final_Report.pdf"

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=72,
        rightMargin=72,
        topMargin=72,
        bottomMargin=72,
        title="Final Report",
        author="AIE1902 Project Team",
    )

    story: List = []

    story.append(
        Paragraph(
            "Multimodal Differences in Comment Sections under Popular vs Unpopular Animal Videos",
            styles["Title"],
        )
    )
    story.append(Spacer(1, 0.15 * cm))
    story.append(
        Paragraph(
            "Ashirmatov Aman, Sunggat Abdirazak, Yifei Jiang, Libeihe Hao, Zheyu Jiang<br/>"
            "AIE1902: AI Explorations II (CUHK-Shenzhen) - Spring 2026",
            styles["Author"],
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    abstract_text = (
        f"This report analyzes {analysis['meta']['rows_dataset_used']} comments from "
        f"{len(post_groups)} animal-video posts ({post_group_counts.get('popular', 0)} popular and "
        f"{post_group_counts.get('unpopular', 0)} unpopular posts) collected across "
        f"{len(platform_counts)} platforms. We combine zero-shot CLIP labeling, OpenAI-based visual "
        "feature scoring, and advanced statistical testing to compare engagement, textual composition, "
        "and multimodal patterns in comment sections. The strongest robust findings are: "
        f"(1) higher engagement under popular videos (likes p={fmt(likes_row.get('p_value'))}, "
        f"q={fmt(likes_row.get('q_value_fdr_bh'))}); and (2) higher text overlay density in image comments "
        f"under unpopular videos (p={fmt(overlay_row.get('p_value'))}, q={fmt(overlay_row.get('q_value_fdr_bh'))}, "
        f"Cliff's delta={fmt(overlay_row.get('cliffs_delta'))}). By contrast, comment-type composition "
        "and raw sentiment show no reliable group differences after multiple-testing correction."
    )
    story.append(Paragraph("<b>Abstract</b>", styles["Heading1"]))
    story.append(Paragraph(abstract_text, styles["Normal"]))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("<b>1. Introduction</b>", styles["Heading1"]))
    story.append(
        Paragraph(
            "Animal short-video comment sections are highly multimodal: users react through text, emojis, "
            "memes, and image replies. Our research question is: <i>What differences exist in the characteristics "
            "of comment sections under popular versus unpopular animal-related videos?</i> We focus on three "
            "dimensions: engagement (likes), textual/categorical behavior, and visual feature differences in photo comments.",
            styles["Normal"],
        )
    )

    story.append(Paragraph("<b>2. Data and Methods</b>", styles["Heading1"]))
    story.append(Paragraph("<b>2.1 Dataset</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            f"The final dataset contains {analysis['meta']['rows_dataset_used']} comments from {len(post_groups)} posts. "
            f"Comment groups: popular={qa_report['group_distribution'].get('popular', 0)}, "
            f"unpopular={qa_report['group_distribution'].get('unpopular', 0)}. "
            f"Image-comment rows with valid feature scores: {analysis['meta']['rows_photo_scores_used']}. "
            f"Data sources span platforms: "
            + ", ".join(f"{k} ({v} posts)" for k, v in sorted(platform_counts.items()))
            + ".",
            styles["Normal"],
        )
    )
    story.append(Paragraph("<b>2.2 Pipeline</b>", styles["Heading2"]))
    pipeline_lines = [
        "1) Raw data screenshots collection (Google Drive archive).",
        "2) Raw cropping and cleaning (ChatGPT-assisted).",
        "3) Zero-shot CLIP labeling (`zero_shot_clip.py`, model `openai/clip-vit-base-patch32`).",
        "4) Visual feature extraction for photo comments (`features/score_photos.py`, model `gpt-4.1-mini`).",
        "5) Advanced statistics and QA (`statistics/advanced_stat_analysis.py`, `advanced_stat_plots.py`).",
    ]
    for line in pipeline_lines:
        story.append(Paragraph(line, styles["Normal"]))
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("<b>2.3 Statistical Procedure</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            "Numeric variables were tested with Mann-Whitney U (with Cliff's delta and Cohen's d). "
            "Categorical variables were tested with chi-square (with Cramer's V). We applied Benjamini-Hochberg "
            "FDR correction across all tests. QA rules: blank likes -> 0; blank text -> photo-only placeholder.",
            styles["Normal"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("<b>3. Results</b>", styles["Heading1"]))
    story.append(Paragraph("<b>3.1 Engagement Differences</b>", styles["Heading2"]))

    engagement_table = Table(
        [
            [
                "Feature",
                "Popular Mean",
                "Unpopular Mean",
                "Median (Pop/Unpop)",
                "Cliff's delta",
                "p-value",
                "q (FDR)",
                "Interpretation",
            ],
            [
                "likes",
                fmt(likes_row.get("mean_popular"), 2),
                fmt(likes_row.get("mean_unpopular"), 2),
                f"{fmt(likes_row.get('median_popular'), 1)} / {fmt(likes_row.get('median_unpopular'), 1)}",
                fmt(likes_row.get("cliffs_delta"), 4),
                fmt(likes_row.get("p_value"), 6),
                fmt(likes_row.get("q_value_fdr_bh"), 6),
                significance_label(likes_row),
            ],
            [
                "likes_log1p",
                fmt(likes_log_row.get("mean_popular"), 4),
                fmt(likes_log_row.get("mean_unpopular"), 4),
                f"{fmt(likes_log_row.get('median_popular'), 4)} / {fmt(likes_log_row.get('median_unpopular'), 4)}",
                fmt(likes_log_row.get("cliffs_delta"), 4),
                fmt(likes_log_row.get("p_value"), 6),
                fmt(likes_log_row.get("q_value_fdr_bh"), 6),
                significance_label(likes_log_row),
            ],
        ],
        colWidths=[2.2 * cm, 1.8 * cm, 1.9 * cm, 2.1 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 3.0 * cm],
    )
    engagement_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), BODY_FONT),
                ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                ("ALIGN", (1, 1), (6, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(engagement_table)
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            f"Popular comments show higher central tendency (median {fmt(likes_row.get('median_popular'), 1)} vs "
            f"{fmt(likes_row.get('median_unpopular'), 1)} likes). This effect remains significant after FDR correction.",
            styles["Normal"],
        )
    )

    story.append(
        Paragraph(
            "Because likes are heavily right-skewed, we interpret both raw likes and log1p(likes). "
            "The raw panel highlights the long-tail outliers, while the log panel confirms that the group "
            "difference is not driven by only a few extreme comments.",
            styles["Normal"],
        )
    )
    add_figure_with_note(
        story,
        ROOT / "statistics" / "advanced_stats" / "plots" / "likes_distribution.png",
        "Figure 1. Raw and log-transformed likes distributions by group.",
        "Figure 1 interpretation: the popular group keeps a consistently higher distribution center in both scales, "
        "so the engagement gap remains after reducing skew influence.",
        styles,
    )

    story.append(Paragraph("<b>3.2 Textual and Categorical Framing Patterns</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            "We tested all categorical distributions in the dataset: comment type, raw sentiment tags, and "
            "CLIP sentiment tags. This section reports complete inferential results for all three variables.",
            styles["Normal"],
        )
    )
    story.append(Paragraph(comment_type_text, styles["Small"]))
    story.append(Paragraph(raw_sentiment_text, styles["Small"]))
    story.append(Paragraph(clip_sentiment_text, styles["Small"]))
    story.append(Spacer(1, 0.15 * cm))

    cat_table_data = [["Feature", "p-value", "q (FDR)", "Cramer's V", "Interpretation"]]
    for feature_name in ["comment_type", "raw_sentiment", "clip_sentiment"]:
        row = categorical_by_feature.get(feature_name, {})
        cat_table_data.append(
            [
                feature_name,
                fmt(row.get("p_value"), 6),
                fmt(row.get("q_value_fdr_bh"), 6),
                fmt(row.get("cramers_v"), 4),
                significance_label(row),
            ]
        )

    cat_table = Table(
        cat_table_data,
        colWidths=[3.2 * cm, 2.4 * cm, 2.4 * cm, 2.5 * cm, 5.0 * cm],
    )
    cat_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), BODY_FONT),
                ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                ("ALIGN", (1, 1), (3, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(cat_table)
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "After FDR correction, none of the categorical distributions cross q < 0.05. "
            "CLIP sentiment remains the strongest borderline signal (q near 0.05), while comment type and raw "
            "sentiment are clearly non-significant.",
            styles["Normal"],
        )
    )

    story.append(
        Paragraph(
            "The next two plots visualize relative composition rather than inferential significance. "
            "They are used to understand direction and practical differences, while the table above remains the main "
            "decision criterion for statistical reliability.",
            styles["Normal"],
        )
    )
    add_figure_with_note(
        story,
        ROOT / "statistics" / "advanced_stats" / "plots" / "comment_type_distribution.png",
        "Figure 2. Comment-type shares by group.",
        "Figure 2 interpretation: text comments dominate in both groups, and non-text categories vary only slightly, "
        "which is consistent with the non-significant chi-square result for comment type.",
        styles,
    )
    add_figure_with_note(
        story,
        ROOT / "statistics" / "advanced_stats" / "plots" / "raw_sentiment_distribution.png",
        "Figure 3. Raw sentiment share by group.",
        "Figure 3 interpretation: unpopular comments show relatively more humor and less negative sentiment, but "
        "the overall sentiment composition overlap is still large enough that the corrected test is non-significant.",
        styles,
    )

    story.append(Paragraph("<b>3.3 Visual Tone and Image-Comment Features</b>", styles["Heading2"]))

    visual_features = [
        "emotional_intensity",
        "positivity",
        "humor_strength",
        "meme_strength",
        "text_overlay_density",
        "controversy_trigger",
    ]
    visual_table_data = [
        ["Feature", "Popular Mean", "Unpopular Mean", "Cliff's delta", "p-value", "q (FDR)", "Interpretation"]
    ]
    for feature_name in visual_features:
        row = numeric_by_feature.get(feature_name, {})
        visual_table_data.append(
            [
                feature_name,
                fmt(row.get("mean_popular"), 4),
                fmt(row.get("mean_unpopular"), 4),
                fmt(row.get("cliffs_delta"), 4),
                fmt(row.get("p_value"), 6),
                fmt(row.get("q_value_fdr_bh"), 6),
                significance_label(row),
            ]
        )

    visual_table = Table(
        visual_table_data,
        colWidths=[3.4 * cm, 1.8 * cm, 2.0 * cm, 1.8 * cm, 1.7 * cm, 1.7 * cm, 4.0 * cm],
    )
    visual_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), BODY_FONT),
                ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT),
                ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                ("ALIGN", (1, 1), (5, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(visual_table)
    story.append(Spacer(1, 0.2 * cm))

    top_contrib = contrib_rows[0] if contrib_rows else {}
    second_contrib = contrib_rows[1] if len(contrib_rows) > 1 else {}
    story.append(
        Paragraph(
            f"The strongest visual separator is `{top_contrib.get('feature', 'n/a')}` "
            f"(normalized contribution {fmt(top_contrib.get('contribution_0_1'), 3)}; "
            f"r={fmt(top_contrib.get('point_biserial_r'), 3)}). "
            f"The next strongest is `{second_contrib.get('feature', 'n/a')}` "
            f"(r={fmt(second_contrib.get('point_biserial_r'), 3)}). "
            "Only text-overlay density remains significant after FDR correction; other visual scores are directional but not robust.",
            styles["Normal"],
        )
    )

    story.append(
        Paragraph(
            "To separate magnitude from ranking, Figure 4 shows absolute mean levels by feature, while Figure 5 "
            "shows standardized contribution strength for group separation.",
            styles["Normal"],
        )
    )
    add_figure_with_note(
        story,
        ROOT / "features" / "plots" / "means.png",
        "Figure 4. Mean visual feature values by group (photo comments only).",
        "Figure 4 interpretation: popular image comments tend to score higher on positivity and humor-related dimensions, "
        "whereas unpopular image comments are higher on text overlay density.",
        styles,
    )
    add_figure_with_note(
        story,
        ROOT / "features" / "plots" / "contrib.png",
        "Figure 5. Relative contribution of visual features for separating groups.",
        "Figure 5 interpretation: text-overlay density is the dominant separator, positivity is the second strongest, "
        "and controversy trigger contributes close to zero discrimination.",
        styles,
    )

    story.append(Paragraph("<b>3.4 Text-Image Alignment</b>", styles["Heading2"]))
    alignment = alignment_stats
    alignment_table = Table(
        [
            ["Group", "Aligned", "Mixed", "Contradictory", "Alignment rate"],
            [
                "popular",
                str(alignment["by_group"]["popular"]["aligned"]),
                str(alignment["by_group"]["popular"]["mixed"]),
                str(alignment["by_group"]["popular"]["contradictory"]),
                fmt(alignment["aligned_rates"]["popular"], 3),
            ],
            [
                "unpopular",
                str(alignment["by_group"]["unpopular"]["aligned"]),
                str(alignment["by_group"]["unpopular"]["mixed"]),
                str(alignment["by_group"]["unpopular"]["contradictory"]),
                fmt(alignment["aligned_rates"]["unpopular"], 3),
            ],
        ],
        colWidths=[2.7 * cm, 2.2 * cm, 2.2 * cm, 2.5 * cm, 3.0 * cm],
    )
    alignment_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), BODY_FONT),
                ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(alignment_table)
    story.append(Spacer(1, 0.18 * cm))
    story.append(
        Paragraph(
            f"Alignment analysis used {alignment.get('total_used', 0)} rows. "
            f"Chi-square p={fmt(alignment.get('p_value'), 6)}, "
            f"Cramer's V={fmt(alignment.get('cramers_v'), 4)}. "
            "This checks whether cross-modal coherence differs by group after collapsing tone into positive/negative/neutral bins.",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            "The following diagnostic plots summarize numeric effect direction and global significance ranking across all tests. "
            "Together they help distinguish robust effects from suggestive but unstable signals.",
            styles["Normal"],
        )
    )
    add_figure_with_note(
        story,
        ROOT / "statistics" / "advanced_stats" / "plots" / "numeric_effect_sizes.png",
        "Figure 6. Cliff's delta across all numeric features (dataset + photo features).",
        "Figure 6 interpretation: engagement metrics and text-overlay density are among the largest absolute effects, "
        "while several other photo features remain moderate or small.",
        styles,
    )
    story.append(PageBreak())
    story.append(Paragraph("<b>3.5 Regression: Predicting Engagement from Multimodal Features</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            "Before coefficient-level interpretation, we keep a global inferential reference (Figure 7) to show "
            "where regression-based findings sit relative to all univariate tests in the study.",
            styles["Normal"],
        )
    )
    add_figure_with_note(
        story,
        ROOT / "statistics" / "advanced_stats" / "plots" / "pvalue_overview.png",
        "Figure 7. Global p-value overview for every tested feature.",
        "Figure 7 interpretation: only a small subset of features falls clearly below the conventional significance threshold, "
        "which supports a conservative interpretation focused on the most stable effects.",
        styles,
        max_height=5.3 * cm,
    )
    if regression is None:
        story.append(
            Paragraph(
                "Regression model could not be estimated from available rows/dependencies. "
                "The report still includes full non-parametric and categorical comparisons above.",
                styles["Normal"],
            )
        )
    else:
        story.append(
            Paragraph(
                f"OLS on photo comments (n={regression['n']}) with dependent variable log1p(likes). "
                f"Model fit: R2={fmt(regression['r2'], 3)}, Adj.R2={fmt(regression['adj_r2'], 3)}, "
                f"F={fmt(regression['f_stat'], 3)}, p={fmt(regression['f_p'], 6)}.",
                styles["Normal"],
            )
        )
        story.append(
            Paragraph(
                "This model evaluates whether group membership and visual features explain engagement jointly, "
                "instead of one variable at a time. Coefficients therefore represent conditional effects "
                "while holding other predictors fixed.",
                styles["Normal"],
            )
        )
        reg_table_data = [["Variable", "Beta", "SE", "t", "p-value"]]
        for row in regression["rows"]:
            reg_table_data.append(
                [
                    row["variable"],
                    fmt(row["beta"], 4),
                    fmt(row["se"], 4),
                    fmt(row["t"], 3),
                    fmt(row["p"], 6),
                ]
            )
        reg_table = Table(
            reg_table_data,
            colWidths=[5.4 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm],
        )
        reg_table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), BODY_FONT),
                    ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                    ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ]
            )
        )
        story.append(reg_table)
        story.append(Spacer(1, 0.15 * cm))

        significant_predictors = [
            r for r in regression["rows"] if r["variable"] != "Intercept" and (r["p"] is not None and r["p"] < 0.05)
        ]
        if significant_predictors:
            significant_predictors.sort(key=lambda x: abs(x["beta"]), reverse=True)
            strongest = significant_predictors[0]
            story.append(
                Paragraph(
                    f"Strongest significant predictor by |beta|: {strongest['variable']} "
                    f"(beta={fmt(strongest['beta'], 4)}, p={fmt(strongest['p'], 6)}).",
                    styles["Normal"],
                )
            )
            story.append(
                Paragraph(
                    "Taken together with Sections 3.1-3.4, this indicates that engagement is shaped by both "
                    "group-level differences and selected visual cues, but only a subset of cues remains "
                    "statistically stable in multivariate settings.",
                    styles["Normal"],
                )
            )
        else:
            story.append(
                Paragraph(
                    "No individual predictor reaches p < 0.05 in this multivariate specification; "
                    "interpretation should focus on directionality and model-level fit.",
                    styles["Normal"],
                )
            )
    story.append(Paragraph("<b>4. Discussion</b>", styles["Heading1"]))
    story.append(
        Paragraph(
            "The most reproducible contrast between popular and unpopular video comment sections is not raw "
            "sentiment composition but a combination of engagement and visual style. Popular sections accumulate "
            "more likes, while unpopular sections show denser text overlays in image replies. This pattern "
            "suggests that community interaction dynamics and comment visual formatting may be stronger signals "
            "than basic sentiment labels alone.",
            styles["Normal"],
        )
    )
    story.append(Paragraph("<b>4.1 Validity and Limitations</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            f"- Blank likes interpreted as 0: {qa_report.get('likes_imputed_as_zero_count', 0)} rows.<br/>"
            f"- Blank text interpreted as photo-only: {qa_report.get('photo_only_comment_count', 0)} rows.<br/>"
            f"- Likes are strongly right-skewed (median={fmt(qa_report['likes_summary'].get('median'), 1)}, "
            f"max={fmt(qa_report['likes_summary'].get('max'), 0)}; max/median="
            f"{fmt(qa_report.get('likes_max_to_median_ratio'), 1)}).<br/>"
            f"- IQR outliers in likes: {qa_report.get('likes_outliers_iqr_count', 0)}.<br/>"
            f"- Image-comment type without physical image reply: "
            f"{qa_report.get('image_comment_type_without_image_reply', 0)} row.<br/>"
            f"- Photo feature range violations: {qa_report.get('photo_score_range_violations', 0)}.",
            styles["Normal"],
        )
    )

    story.append(Paragraph("<b>5. Conclusion</b>", styles["Heading1"]))
    story.append(
        Paragraph(
            "In this project, multimodal analysis reveals that popular video comment sections are associated "
            "with stronger engagement, while unpopular sections are characterized by more text-heavy image replies. "
            "Several additional signals (positivity, CLIP sentiment) are promising but statistically borderline after "
            "FDR correction. Future work should increase photo-comment sample size and add human annotation checks "
            "for multilingual and meme-heavy content.",
            styles["Normal"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("<b>Team Contributions</b>", styles["Heading1"]))
    team_table = Table(
        [
            ["Member", "Primary Contributions"],
            [
                "Ashirmatov Aman",
                "Data cleaning, CLIP pipeline, feature extraction, statistical analysis, final analysis, report PDF.",
            ],
            [
                "Sunggat Abdirazak",
                "Environment setup, Git workflow, API keys, raw data collection.",
            ],
            [
                "Yifei Jiang",
                "Presentation materials (PPTX), API keys, CLIP support.",
            ],
            [
                "Libeihe Hao",
                "Environment setup, Git workflow, API keys, raw data collection.",
            ],
            [
                "Zheyu Jiang",
                "Environment setup, Git workflow, API keys, raw data collection.",
            ],
        ],
        colWidths=[4.5 * cm, 12.0 * cm],
    )
    team_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), BODY_FONT),
                ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(team_table)
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("<b>Reproducibility</b>", styles["Heading1"]))
    reproducibility_lines = [
        "1) `python zero_shot_clip.py --input dataset.json --output dataset_zero_shot_clipl.json`",
        "2) `python features/score_photos.py --input dataset.json --output features/photo_scores.json`",
        "3) `python features/plot_scores.py --input features/photo_scores.json --out-dir features/plots`",
        "4) `python statistics/advanced_stat_analysis.py --dataset dataset_zero_shot_clipl.json --photo-scores features/photo_scores.json --out-dir statistics/advanced_stats`",
        "5) `python statistics/advanced_stat_plots.py --dataset dataset_zero_shot_clipl.json --analysis-json statistics/advanced_stats/analysis_results.json --out-dir statistics/advanced_stats/plots`",
        "6) `python analyze.py` (LLM synthesis into `conclusion.md`, optional for narrative drafting).",
    ]
    for line in reproducibility_lines:
        story.append(Paragraph(line, styles["Small"]))
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("<b>References</b>", styles["Heading1"]))
    references = [
        "Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP).",
        "Mann, H. B., & Whitney, D. R. (1947). On a Test of Whether One of Two Random Variables Is Stochastically Larger Than the Other.",
        "Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing.",
        "OpenAI API documentation (used for multimodal feature scoring and synthesis).",
    ]
    for ref in references:
        story.append(Paragraph(f"- {ref}", styles["Small"]))
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("<b>Appendix: Key Prompt Snippets</b>", styles["Heading1"]))
    story.append(
        Paragraph(
            "Photo scoring schema (`features/score_photos.py`): emotional_intensity, positivity, humor_strength, "
            "meme_strength, text_overlay_density, controversy_trigger (all constrained to [0,1]).",
            styles["Small"],
        )
    )
    story.append(
        Paragraph(
            "Conclusion synthesis (`analyze.py`): combine QA report, numeric/categorical tests, contribution table, "
            "and explain practical differences between popular and unpopular sections without inventing numbers.",
            styles["Small"],
        )
    )

    doc.build(story)
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
