"""Run the eval set and report routing, retrieval and answer accuracy.

Usage:
    python -m evals.run_evals                          # all questions
    python -m evals.run_evals --only sql               # one category (sql / vector / both)
    python -m evals.run_evals --ids vec-08 both-04     # specific questions
    python -m evals.run_evals --rescore evals/results/X.json
                                                       # re-grade a saved run, no LLM calls

Each question in questions.json has:
  route            tools the question needs: ["sql"], ["vector"] or ["sql", "vector"]
  must_contain     list of keyword groups; the answer must contain at least one keyword from
                   EVERY group (case-insensitive). E.g. [["43"]] or [["rain", "wet"], ["12.5"]]
  source           (text questions) the Wikipedia article that should be retrieved

Metrics:
  routing   (recall) every needed tool was used. Missing one means missing information.
  exact     only the needed tools were used. Extra calls aren't wrong, but cost latency.
  retrieval the expected article was among the retrieved chunks.
  answer    the answer contains the key facts.

Results are saved to evals/results/<timestamp>.json so runs can be compared over time.
"""

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).parent
TOOL_TO_ROUTE = {"query_database": "sql", "search_race_reports": "vector"}
# Groq free tier allows ~8,000 tokens/minute and one question uses ~3-8k tokens. Without a pause,
# the SDK silently waits out rate limits and the measured latency becomes mostly waiting.
SECONDS_BETWEEN_QUESTIONS = 25

# LLMs often write typographic dashes and spaces (e.g. U+2011 non-breaking hyphen in
# "safety‑car"). Treat every dash and space variant as a plain space before matching.
DASHES_AND_SPACES = re.compile(r"[\s\-‐-―  ]+")


def normalise(text: str) -> str:
    return DASHES_AND_SPACES.sub(" ", text.lower())


def check_answer(text: str, must_contain: list[list[str]]) -> bool:
    text = normalise(text)
    return all(any(normalise(keyword) in text for keyword in group) for group in must_contain)


def score(question: dict, record: dict) -> dict:
    """Add the metric fields to a record (works on fresh and saved runs alike)."""
    needed, used = set(question["route"]), set(record["actual_route"])
    record["route_ok"] = needed <= used
    record["route_exact"] = needed == used
    record["answer_ok"] = check_answer(record["answer"], question["must_contain"])
    if "source" in question and "retrieved_titles" in record:
        record["retrieval_ok"] = question["source"] in record["retrieved_titles"]
    return record


def run_question(question: dict) -> dict:
    from f1rag.agent import ask  # imported here so --rescore works without loading models

    answer = ask(question["question"])
    return {
        "id": question["id"], "category": question["category"],
        "question": question["question"], "answer": answer.text,
        "latency_s": round(answer.latency_s, 2),
        "actual_route": sorted({TOOL_TO_ROUTE.get(c.name, c.name) for c in answer.tool_calls}),
        "retrieved_titles": sorted({hit["title"] for c in answer.tool_calls
                                    if c.name == "search_race_reports"
                                    and isinstance(c.result, list) for hit in c.result}),
        "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in answer.tool_calls],
    }


def summarise(records: list[dict], model: str) -> None:
    def rate(key: str, rows: list[dict]) -> str:
        rows = [r for r in rows if key in r]
        return f"{sum(r[key] for r in rows)}/{len(rows)}" if rows else "-"

    print(f"\nModel: {model}")
    print(f"{'category':<10}{'routing':>9}{'exact':>8}{'retrieval':>11}{'answer':>9}")
    for category in ["sql", "vector", "both", "all"]:
        rows = records if category == "all" else [r for r in records if r["category"] == category]
        if rows:
            print(f"{category:<10}{rate('route_ok', rows):>9}{rate('route_exact', rows):>8}"
                  f"{rate('retrieval_ok', rows):>11}{rate('answer_ok', rows):>9}")
    latencies = sorted(r["latency_s"] for r in records)
    print(f"median latency: {latencies[len(latencies) // 2]}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["sql", "vector", "both"])
    parser.add_argument("--rescore", type=Path, help="re-grade a saved results file")
    parser.add_argument("--ids", nargs="+", help="only these question ids, e.g. vec-08")
    args = parser.parse_args()

    questions = {q["id"]: q for q in json.loads((EVAL_DIR / "questions.json").read_text())}

    if args.rescore:
        saved = json.loads(args.rescore.read_text())
        records = [score(questions[r["id"]], r) for r in saved["records"]]
        summarise(records, saved["model"])
        return

    from f1rag.llm import model_name

    from openai import RateLimitError

    selected = [q for q in questions.values() if not args.only or q["category"] == args.only]
    if args.ids:
        selected = [q for q in selected if q["id"] in args.ids]
    records = []
    for i, q in enumerate(selected, 1):
        try:
            record = score(q, run_question(q))
        except RateLimitError as exc:
            # Free tiers also have a daily token cap. Stop cleanly and keep what we have,
            # instead of crashing and losing every result so far.
            print(f"Rate limit reached at {q['id']}, saving partial results.\n  {exc}")
            break
        records.append(record)
        marks = " ".join(f"{k.split('_')[0]}={'✓' if record[k] else '✗'}"
                         for k in ("route_ok", "retrieval_ok", "answer_ok") if k in record)
        print(f"[{i}/{len(selected)}] {q['id']}: {marks}  ({record['latency_s']}s)")
        if i < len(selected):
            time.sleep(SECONDS_BETWEEN_QUESTIONS)

    if not records:
        return
    summarise(records, model_name())
    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out_file.write_text(json.dumps({"model": model_name(), "records": records}, indent=2))
    print(f"saved {out_file.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
