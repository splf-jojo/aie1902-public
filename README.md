# AIE1902 — Privacy-Safe Research Toolkit

This is a source-only, publication-ready copy of an AIE1902 research project for analyzing comment-section characteristics across video-popularity groups.

## Privacy and publication boundary

The repository intentionally contains **no raw or derived research data**. The following were excluded before publication:

- Bilibili session cookies, API keys, and local `.env` files;
- scraped comments, author identifiers, media, and image files;
- raw datasets, model annotations, statistical tables, plots, and reports;
- archives and local development environments.

All private inputs and outputs belong under `private_data/`, which Git ignores. Do not commit datasets, screenshots, report exports, cookies, credentials, or any content that could identify a person. The included scraper deliberately does not save author names or account IDs and redacts a small set of obvious identifiers from comment text; this is not a substitute for a manual privacy review.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in your local `.env` only if you run the OpenAI-backed scripts. `BILIBILI_COOKIE` is needed only for `scraping.py` and must never be added to Git.

## Use with authorized data only

Supply your own lawfully collected, consented-to, and anonymized data in `private_data/`. The analysis scripts expect a JSON object with a `data` array; rows are expected to include fields such as `id`, `post_id`, `group`, `comment_type`, `text`, `likes`, and optional `metadata.video_image` / `image_reply` paths.

Example pipeline (all paths below remain ignored):

```bash
python scraping.py --bvid YOUR_BVID --output private_data/comments.csv --max-pages 1
python zero_shot_clip.py --input private_data/dataset.json --output private_data/dataset_zero_shot_clip.json
python features/score_photos.py --input private_data/dataset.json --output private_data/photo_scores.json
python features/plot_scores.py --input private_data/photo_scores.json --out-dir private_data/plots
python statistics/advanced_stat_analysis.py \
  --dataset private_data/dataset_zero_shot_clip.json \
  --photo-scores private_data/photo_scores.json \
  --out-dir private_data/advanced_stats
python statistics/advanced_stat_plots.py \
  --dataset private_data/dataset_zero_shot_clip.json \
  --analysis-json private_data/advanced_stats/analysis_results.json \
  --out-dir private_data/advanced_stats/plots
```

`analyze.py` and `build_final_report.py` are retained as project utilities. They expect generated artifacts in their historical default locations, so run them only in a private working copy after reviewing the data and outputs.

## Responsible use

Before collecting or publishing any results, verify Bilibili's current terms, API rules, copyright constraints, institutional requirements, and applicable privacy law. Remove direct and indirect identifiers from both raw data and derived outputs, and obtain the necessary permissions before processing media or comments.

## Verification

The clean copy is intended to pass a Python syntax check and command-line help smoke tests without any credentials or data. An end-to-end run requires your own authorized dataset, any required API access, and a manual review of generated outputs before sharing them.
