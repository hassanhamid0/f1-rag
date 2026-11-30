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
  evidence  the retrieved passages contain the facts needed (finer than retrieval).
  answer    the answer contains the key facts.

Results are saved to evals/results/<timestamp>.json so runs can be compared over time.
"""

import argparse
import json
import os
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


# Same for curly apostrophes: the model wrote "I don’t know", the keyword is "don't know".
CURLY_APOSTROPHES = re.compile("[‘’ʼ]")


def normalise(text: str) -> str:
    return DASHES_AND_SPACES.sub(" ", CURLY_APOSTROPHES.sub("'", text.lower()))


def check_answer(text: str, must_contain: list[list[str]]) -> bool:
    text = normalise(text)
    squashed = text.replace(" ", "")

    def found(keyword: str) -> bool:
        # Also compare with spaces removed: "un-lap" normalises to "un lap", keyword "unlap".
        keyword = normalise(keyword)
        return keyword in text or keyword.replace(" ", "") in squashed

    return all(any(found(keyword) for keyword in group) for group in must_contain)


def evidence_groups(question: dict) -> list[list[str]] | None:
    """Keywords the retrieved passages must contain for the answer to be supportable.

    For text questions that's the answer keywords themselves; "both" questions list only
    their text-side facts under "evidence" (numbers come from SQL, not passages).
    """
    if "evidence" in question:
        return question["evidence"]
    if question["category"] == "vector" and "source" in question:
        return question["must_contain"]
    return None


def replay_searches(record: dict, mode: str = "hybrid") -> str:
    """Re-run the record's vector searches and return the retrieved text.

    Vector search is deterministic (same query + same corpus = same chunks), so this gives
    exactly what the model saw, without any LLM calls. Only valid while the corpus is
    unchanged since the run was made, and with the retrieval mode the run used.
    """
    from f1rag.tools.vector_tool import search_text

    return "\n".join(hit["content"]
                     for call in record["tool_calls"] if call["name"] == "search_race_reports"
                     for hit in search_text(call["arguments"].get("query", ""),
                                            season=call["arguments"].get("season"), mode=mode))


def score(question: dict, record: dict, retrieval: str = "hybrid") -> dict:
    """Add the metric fields to a record (works on fresh and saved runs alike)."""
    needed, used = set(question["route"]), set(record["actual_route"])
    record["route_ok"] = needed <= used
    record["route_exact"] = needed == used
    record["answer_ok"] = check_answer(record["answer"], question["must_contain"])
    if "source" in question and "retrieved_titles" in record:
        record["retrieval_ok"] = question["source"] in record["retrieved_titles"]
    groups = evidence_groups(question)
    if groups and "tool_calls" in record:
        # Finer than retrieval_ok: right article is not enough, the passages that were
        # retrieved must contain the facts (the São Paulo "rain" miss passed retrieval_ok).
        record["evidence_ok"] = check_answer(replay_searches(record, retrieval), groups)
    return record


def run_question(question: dict) -> dict:
    from f1rag.agent import ask  # imported here so --rescore works without loading models

    answer = ask(question["question"])
    return {
        "id": question["id"], "category": question["category"],
        "question": question["question"], "answer": answer.text,
        "latency_s": round(answer.latency_s, 2), "tokens": answer.tokens,
        "actual_route": sorted({TOOL_TO_ROUTE.get(c.name, c.name) for c in answer.tool_calls}),
        "retrieved_titles": sorted({hit["title"] for c in answer.tool_calls
                                    if c.name == "search_race_reports"
                                    and isinstance(c.result, list) for hit in c.result}),
        "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in answer.tool_calls],
    }


def summarise(records: list[dict], model: str, effort: str) -> None:
    def rate(key: str, rows: list[dict]) -> str:
        rows = [r for r in rows if key in r]
        return f"{sum(r[key] for r in rows)}/{len(rows)}" if rows else "-"

    print(f"\nModel: {model}  reasoning effort: {effort}")
    print(f"{'category':<10}{'routing':>9}{'exact':>8}{'retrieval':>11}{'evidence':>10}{'answer':>9}")
    for category in ["sql", "vector", "both", "all"]:
        rows = records if category == "all" else [r for r in records if r["category"] == category]
        if rows:
            print(f"{category:<10}{rate('route_ok', rows):>9}{rate('route_exact', rows):>8}"
                  f"{rate('retrieval_ok', rows):>11}{rate('evidence_ok', rows):>10}"
                  f"{rate('answer_ok', rows):>9}")
    latencies = sorted(r["latency_s"] for r in records)
    print(f"median latency: {latencies[len(latencies) // 2]}s")
    tokens = [r["tokens"] for r in records if "tokens" in r]
    if tokens:
        print(f"tokens: {sum(tokens):,} total, {sum(tokens) // len(tokens):,} per question")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["sql", "vector", "both"])
    parser.add_argument("--rescore", type=Path, help="re-grade a saved results file")
    parser.add_argument("--ids", nargs="+", help="only these question ids, e.g. vec-08")
    args = parser.parse_args()

    questions = {q["id"]: q for q in json.loads((EVAL_DIR / "questions.json").read_text())}

    if args.rescore:
        saved = json.loads(args.rescore.read_text())
        # Runs made before hybrid search existed used pure vector search.
        retrieval = saved.get("retrieval", "vector")
        records = [score(questions[r["id"]], r, retrieval) for r in saved["records"]]
        summarise(records, saved["model"], saved.get("reasoning_effort", "default"))
        return

    from openai import RateLimitError

    from f1rag.llm import model_name

    selected = [q for q in questions.values() if not args.only or q["category"] == args.only]
    if args.ids:
        selected = [q for q in selected if q["id"] in args.ids]

    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    settings = {"model": model_name(), "retrieval": "hybrid",
                "reasoning_effort": os.getenv("LLM_REASONING_EFFORT") or "default"}
    records = []

    for i, q in enumerate(selected, 1):
        try:
            record = score(q, run_question(q))
        except RateLimitError as exc:
            # Free tiers also have a daily token cap: stop cleanly, keeping results so far.
            print(f"Rate limit reached at {q['id']}, stopping.\n  {exc}")
            break
        except Exception as exc:  # any other failure counts against the system, not the run
            record = {"id": q["id"], "category": q["category"], "question": q["question"],
                      "answer": "", "error": f"{exc.__class__.__name__}: {exc}",
                      "latency_s": 0.0, "tokens": 0, "actual_route": [], "retrieved_titles": []}
            record = score(q, record)
            print(f"  error on {q['id']}: {record['error'][:150]}")
        records.append(record)
        # Save after every question, so a crash never loses a whole run.
        out_file.write_text(json.dumps({**settings, "records": records}, indent=2))

        marks = " ".join(f"{k.split('_')[0]}={'✓' if record[k] else '✗'}"
                         for k in ("route_ok", "retrieval_ok", "evidence_ok", "answer_ok")
                         if k in record)
        print(f"[{i}/{len(selected)}] {q['id']}: {marks}  ({record['latency_s']}s)")
        if i < len(selected):
            time.sleep(SECONDS_BETWEEN_QUESTIONS)

    if records:
        summarise(records, model_name(), settings["reasoning_effort"])
        print(f"saved {out_file.relative_to(EVAL_DIR.parent)}")

if __name__ == "__main__":
    main()
