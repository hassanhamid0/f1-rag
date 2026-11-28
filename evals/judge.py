"""LLM-as-judge groundedness check for a saved eval run.

Usage:
    python -m evals.judge evals/results/<run>.json [--ids vec-04 vec-12]

For every answer, a *different* model (JUDGE_MODEL) gets the question, the answer and the exact
evidence the system saw, and lists claims the evidence doesn't support. The evidence is rebuilt
offline: SQL queries are re-run and searches replayed (both deterministic, valid while data and
corpus are unchanged since the run).

Why a different model: a model grading its own answers tends to agree with itself. A separate
model also has its own free-tier daily quota.
"""

import argparse
import json
import os
import time
from pathlib import Path

from evals.run_evals import SECONDS_BETWEEN_QUESTIONS
from f1rag.llm import client

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen/qwen3.8-27b")

JUDGE_PROMPT = """You check whether an answer from a Formula 1 question-answering system is
grounded in its evidence. The evidence is everything the system retrieved: SQL query results
and text passages. List every factual claim in the ANSWER that the EVIDENCE does not support.

Do NOT flag:
- unit or format conversions (e.g. 90275 ms written as 1:30.275, a position number as "second");
- general F1 vocabulary (e.g. that pole position means starting first);
- source citations, or statements that the data does not contain the answer.

Reply with JSON only: {{"unsupported_claims": ["..."], "grounded": true or false}}
"grounded" is true only if "unsupported_claims" is empty.

QUESTION: {question}

EVIDENCE:
{evidence}

ANSWER:
{answer}"""


def rebuild_evidence(record: dict, retrieval: str) -> str:
    """Re-run the record's tool calls to recover exactly what the system saw."""
    from f1rag.tools.sql_tool import run_sql
    from f1rag.tools.vector_tool import search_text

    parts = []
    for call in record["tool_calls"]:
        args = call["arguments"]
        if call["name"] == "query_database":
            parts.append(f"[SQL] {args.get('sql', '')}\n{json.dumps(run_sql(args.get('sql', '')))}")
        elif call["name"] == "search_race_reports":
            for hit in search_text(args.get("query", ""), season=args.get("season"), mode=retrieval):
                parts.append(f"[PASSAGE] {hit['content']}")
    return "\n\n".join(parts) or "(no tools were used)"


def judge(record: dict, retrieval: str) -> dict:
    prompt = JUDGE_PROMPT.format(question=record["question"], answer=record["answer"],
                                 evidence=rebuild_evidence(record, retrieval))
    response = client().chat.completions.create(
        model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}],
        temperature=0, response_format={"type": "json_object"},
    )
    verdict = json.loads(response.choices[0].message.content)
    verdict["grounded"] = bool(verdict.get("grounded")) and not verdict.get("unsupported_claims")
    return verdict


def main() -> None:
    from openai import RateLimitError

    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()

    run = json.loads(args.run.read_text())
    records = [r for r in run["records"] if r.get("answer") and (not args.ids or r["id"] in args.ids)]
    verdicts = {}
    for i, record in enumerate(records, 1):
        try:
            verdicts[record["id"]] = verdict = judge(record, run.get("retrieval", "vector"))
        except RateLimitError as exc:
            print(f"Rate limit reached at {record['id']}, stopping.\n  {exc}")
            break
        claims = "; ".join(verdict.get("unsupported_claims", []))[:200]
        print(f"[{i}/{len(records)}] {record['id']}: grounded={'✓' if verdict['grounded'] else '✗'}"
              + (f"  unsupported: {claims}" if claims else ""))
        if i < len(records):
            time.sleep(SECONDS_BETWEEN_QUESTIONS / 2)

    if verdicts:
        grounded = sum(v["grounded"] for v in verdicts.values())
        print(f"\nJudge: {JUDGE_MODEL}  grounded: {grounded}/{len(verdicts)}")
        out = args.run.with_name(args.run.stem + ".judge.json")
        out.write_text(json.dumps({"judge_model": JUDGE_MODEL, "verdicts": verdicts}, indent=2))
        print(f"saved {out}")


if __name__ == "__main__":
    main()
