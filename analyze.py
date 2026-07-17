#!/usr/bin/env python3
from pathlib import Path
import os

from openai import OpenAI

QUESTION = (
    "What differences exist in the characteristics of comment sections under popular versus "
    "unpopular animal-related videos? We aim to compare the textual and visual content of comments "
    "across videos with different popularity levels and examine how engagement patterns may vary."
)

ARTIFACTS = [
    "statistics/advanced_stats/analysis_results.json",
    "statistics/advanced_stats/qa_report.json",
    "statistics/advanced_stats/numeric_tests.csv",
    "statistics/advanced_stats/categorical_tests.csv",
    "statistics/advanced_stats/qa_manual_sample.csv",
    "statistics/advanced_stats/micro_report.md",
    "statistics/advanced_stats/analysis_results_explained.md",
    "features/plots/contrib.csv",
]

SYSTEM_PROMPT = """You are a senior research analyst.
Use only the provided project artifacts and answer the research question.
Return concise, evidence-based markdown with:
1) Final answer
2) Key differences (textual, visual, engagement)
3) Statistical evidence (p, q/FDR, effect sizes)
4) Practical interpretation
5) Limitations/caveats
Do not invent numbers. Cite concrete metrics from the artifacts."""


def load_api_key() -> bool:
    if os.getenv("OPENAI_API_KEY"):
        return True
    env_path = Path(".env")
    if not env_path.exists():
        return False
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == "OPENAI_API_KEY":
            os.environ["OPENAI_API_KEY"] = value.strip().strip("'").strip('"')
            return bool(os.getenv("OPENAI_API_KEY"))
    return False


def collect_artifacts() -> str:
    chunks = []
    for rel in ARTIFACTS:
        path = Path(rel)
        if path.exists():
            content = path.read_text(encoding="utf-8")
            chunks.append(f"### {rel}\n{content}")
        else:
            chunks.append(f"### {rel}\nMISSING")
    return "\n\n".join(chunks)


def main() -> int:
    if not load_api_key():
        raise SystemExit("OPENAI_API_KEY not found in environment or .env")

    user_prompt = (
        f"Research question:\n{QUESTION}\n\n"
        "Important data interpretation rules already applied in this project:\n"
        "- Blank likes are interpreted as 0 likes.\n"
        "- Blank text is interpreted as a photo-only comment.\n\n"
        "Use ALL artifacts below as project evidence and synthesize a final conclusion.\n\n"
        f"{collect_artifacts()}"
    )

    client = OpenAI()
    response = client.responses.create(
        model="gpt-5.4",
        reasoning={"effort": "high"},
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    output = (response.output_text or "").strip()
    if not output:
        raise SystemExit("Model returned empty output")

    Path("conclusion.md").write_text(output + "\n", encoding="utf-8")
    print("Saved: conclusion.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
