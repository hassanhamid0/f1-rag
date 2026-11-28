"""LLM-as-judge groundedness check for a saved eval run.

Usage:
    python -m evals.judge evals/results/<run>.json [--ids vec-04 vec-12]

For every answer, a *different* model (JUDGE_MODEL) gets the question, the answer and the exact
evidence the system saw. It splits the answer into claims and must quote the evidence that
supports each one; quotes are then verified by string matching, so a claim counts as supported
only with a real quote. (A first version that just listed "unsupported claims" produced false
positives when the support was buried in long evidence.) The evidence is rebuilt
offline: SQL queries are re-run and searches replayed (both deterministic, valid while data and
corpus are unchanged since the run).

Why a different model: a model grading its own answers tends to agree with itself. A separate
model also has its own free-tier daily quota.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

from evals.run_evals import normalise
from f1rag.llm import client

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen/qwen3.8-27b")
JUDGE_PAUSE_SECONDS = 45  # judge replies are ~500-900 tokens; free tier: 1,000 output tokens/min

JUDGE_PROMPT = """You check whether an answer from a Formula 1 question-answering system is
grounded in its evidence. The evidence is everything the system retrieved: SQL query results
and text passages.

Split the ANSWER into its factual claims. For each claim, search the EVIDENCE for support and
copy the supporting text EXACTLY (a short verbatim excerpt, at most 20 words; for SQL results
quote the relevant "column=value" text, e.g. "points=3.00"). If nothing in the evidence supports
the claim, use null.

Some claims are DERIVED from the SQL results: computed from them (e.g. a points gap from two
totals) or supported by a SQL query's condition together with its result (e.g. "WHERE
fastest_lap_rank = 1" returning one driver). For those, set "evidence_quote" to null and list
every verbatim SQL excerpt the claim is derived from in "derived_from". Claims about text
passages must be quoted directly; never derive them.

Skip, and do not list:
- unit or format conversions (e.g. 90275 ms written as 1:30.275, a position number as "second");
- general F1 vocabulary (e.g. that pole position means starting first);
- source citations, or statements that the data does not contain the answer.

Reply with JSON only:
{{"claims": [{{"claim": "...", "evidence_quote": "..." or null, "derived_from": ["..."] or null}}]}}

QUESTION: {question}

EVIDENCE:
{evidence}

ANSWER:
{answer}"""


def _norm(text: str) -> str:
    return normalise(text).replace('"', "").replace("\u201c", "").replace("\u201d", "").strip(" .")


def quote_found(quote: str, evidence: str) -> bool:
    """Is the judge's quote really in the evidence? Guards against the judge inventing support.

    Judges shorten quotes with ellipses ("Hamilton... was given a penalty"), so the quote is
    split at each ellipsis and every fragment must appear in the evidence (normalised text,
    first 60 characters of each fragment)."""
    fragments = [f for f in re.split(r"\.\.\.|\u2026", quote) if len(_norm(f)) >= 4]
    evidence = _norm(evidence)
    return bool(fragments) and all(_norm(f)[:60] in evidence for f in fragments)


def sql_part(evidence: str) -> str:
    """Only the SQL blocks of the evidence (query text + result rows), without passages."""
    return "\n\n".join(block for block in evidence.split("\n\n") if block.startswith("[SQL]"))


def claim_supported(claim: dict, evidence: str) -> bool:
    """Supported = a verified direct quote, or a derived claim whose inputs are all verified in
    the SQL evidence. Derivations are legitimate for structured data (arithmetic on results, a
    WHERE condition plus its rows); text claims must be quoted directly, otherwise a judge can
    "derive" a claim from real but irrelevant sentences (it did, before this rule).
    For derived claims we verify the inputs exist, not the arithmetic itself."""
    if quote_found(claim.get("evidence_quote") or "", evidence):
        return True
    inputs, sql = claim.get("derived_from") or [], sql_part(evidence)
    return bool(inputs) and all(quote_found(q or "", sql) for q in inputs)


def rebuild_evidence(record: dict, retrieval: str) -> str:
    """Re-run the record's tool calls to recover exactly what the system saw."""
    from f1rag.tools.sql_tool import run_sql
    from f1rag.tools.vector_tool import search_text

    parts = []
    for call in record["tool_calls"]:
        args = call["arguments"]
        if call["name"] == "query_database":
            result = run_sql(args.get("sql", ""))
            # One "column=value" line per row, so the judge can quote results verbatim
            # (quotes from a JSON layout like "points": ["3.00"] never match the text).
            columns = result.get("columns", [])
            rows = [", ".join(f"{c}={v}" for c, v in zip(columns, row, strict=True))
                    for row in result.get("rows", [])]
            parts.append(f"[SQL] {args.get('sql', '')}\n" + ("\n".join(rows) or str(result)))
        elif call["name"] == "search_race_reports":
            hits = search_text(args.get("query", ""), season=args.get("season"), mode=retrieval)
            for hit in hits:
                parts.append(f"[PASSAGE] {hit['content']}")
    return "\n\n".join(parts) or "(no tools were used)"


def judge(record: dict, retrieval: str) -> dict:
    evidence = rebuild_evidence(record, retrieval)
    prompt = JUDGE_PROMPT.format(question=record["question"], answer=record["answer"],
                                 evidence=evidence)
    response = client().chat.completions.create(
        model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}],
        temperature=0, response_format={"type": "json_object"},
        max_tokens=900,  # qwen's free tier allows only 1,000 output tokens per minute
    )
    claims = json.loads(response.choices[0].message.content).get("claims", [])
    # A claim counts as supported only if the judge quoted evidence AND the quote is verifiably
    # in the evidence (the second check is plain string matching, not another LLM call).
    unsupported = [c.get("claim", "") for c in claims if not claim_supported(c, evidence)]
    return {"claims": claims, "unsupported_claims": unsupported, "grounded": not unsupported}


def main() -> None:
    from openai import RateLimitError

    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()

    run = json.loads(args.run.read_text())
    records = [r for r in run["records"]
               if r.get("answer") and (not args.ids or r["id"] in args.ids)]
    # Targeted runs (--ids) go to a separate file so they never overwrite a full judgement.
    out = args.run.with_name(args.run.stem + (".judge-ids.json" if args.ids else ".judge.json"))
    verdicts = {}

    for i, record in enumerate(records, 1):
        try:
            verdict = judge(record, run.get("retrieval", "vector"))
        except RateLimitError as exc:
            print(f"Rate limit reached at {record['id']}, stopping.\n  {exc}")
            break
        except Exception as exc:  # e.g. a reply cut off by max_tokens -> invalid JSON
            verdict = {"error": f"{exc.__class__.__name__}: {exc}"[:300], "grounded": None}
        verdicts[record["id"]] = verdict
        # Save after every answer, so a crash never loses a whole judging run.
        out.write_text(json.dumps({"judge_model": JUDGE_MODEL, "verdicts": verdicts}, indent=2))

        if verdict["grounded"] is None:
            print(f"[{i}/{len(records)}] {record['id']}: judge error ({verdict['error'][:120]})")
        else:
            claims = "; ".join(verdict["unsupported_claims"])[:200]
            mark = "✓" if verdict["grounded"] else "✗"
            print(f"[{i}/{len(records)}] {record['id']}: grounded={mark}"
                  + (f"  unsupported: {claims}" if claims else ""))
        if i < len(records):
            time.sleep(JUDGE_PAUSE_SECONDS)

    judged = [v for v in verdicts.values() if v["grounded"] is not None]
    if judged:
        errors = len(verdicts) - len(judged)
        grounded = sum(v["grounded"] for v in judged)
        print(f"\nJudge: {JUDGE_MODEL}  grounded: {grounded}/{len(judged)}"
              + (f"  ({errors} judge errors excluded)" if errors else ""))
        print(f"saved {out}")

if __name__ == "__main__":
    main()
