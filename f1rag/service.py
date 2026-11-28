"""The app-facing entry point: answer cache, usage limits and query logging around the agent.

    answer, cached = answer_question("Who won in Monza 2024?", session_id="abc")

Order of operations for each question:
  1. Cache: an identical question (same model) was answered before -> return it, 0 tokens.
  2. Limits: refuse if this session asked too many questions recently, or if the whole app
     has used its daily token budget (protects the free tier's daily cap).
  3. Ask the agent, store the answer in the cache, log latency/tokens/tools.

The evals call `agent.ask` directly, so they always measure the real system, never the cache.
"""

import hashlib
import json
import os
import re

from f1rag.agent import Answer, ToolCall, ask
from f1rag.db import connect
from f1rag.llm import model_name

SESSION_LIMIT = 10              # questions per session ...
SESSION_WINDOW_MINUTES = 10     # ... per this many minutes
DEFAULT_DAILY_TOKEN_BUDGET = 180_000  # Groq free tier allows 200k/day; keep a safety margin


class LimitReached(Exception):
    """Raised when a usage limit stops a question. The message is safe to show users."""


def normalise_question(question: str) -> str:
    """'  How many WINS did Max get?? ' -> 'how many wins did max get'"""
    return " ".join(re.sub(r"[^\w\s]", " ", question.lower()).split())


def cache_key(question: str) -> str:
    return hashlib.sha256(f"{model_name()}|{normalise_question(question)}".encode()).hexdigest()


def _to_json(answer: Answer) -> str:
    return json.dumps({
        "text": answer.text, "latency_s": answer.latency_s, "tokens": answer.tokens,
        "tool_calls": [{"name": c.name, "arguments": c.arguments, "result": c.result}
                       for c in answer.tool_calls],
    }, default=str)


def _from_json(data: dict) -> Answer:
    calls = [ToolCall(c["name"], c["arguments"], c["result"]) for c in data["tool_calls"]]
    return Answer(data["text"], calls, data["latency_s"], data["tokens"])


def check_limits(conn, session_id: str) -> None:
    recent = conn.execute(
        "SELECT COUNT(*) FROM query_log WHERE session_id = %s AND NOT cached "
        "AND asked_at > now() - make_interval(mins => %s)",
        (session_id, SESSION_WINDOW_MINUTES),
    ).fetchone()[0]
    if recent >= SESSION_LIMIT:
        raise LimitReached(f"You've asked {SESSION_LIMIT} questions in the last "
                           f"{SESSION_WINDOW_MINUTES} minutes. Please wait a few minutes.")

    budget = int(os.getenv("DAILY_TOKEN_BUDGET", DEFAULT_DAILY_TOKEN_BUDGET))
    used = conn.execute(
        "SELECT COALESCE(SUM(tokens), 0) FROM query_log "
        "WHERE asked_at > now() - interval '24 hours'"
    ).fetchone()[0]
    if used >= budget:
        raise LimitReached("The app has used its free daily LLM allowance. "
                           "Previously asked questions still work; please try new ones later.")


def answer_question(question: str, session_id: str,
                    history: list[tuple[str, str]] | None = None) -> tuple[Answer, bool]:
    """Return (answer, came_from_cache). Raises LimitReached if a usage limit applies.

    With conversation history the cache is skipped in both directions: "and in 2024?" means
    something different in every conversation, so caching it by its text would be wrong.
    """
    key = cache_key(question)
    use_cache = not history
    with connect(autocommit=True) as conn:
        row = conn.execute("SELECT answer FROM answer_cache WHERE cache_key = %s",
                           (key,)).fetchone() if use_cache else None
        if row:
            answer, cached = _from_json(row[0]), True
        else:
            check_limits(conn, session_id)
            answer, cached = ask(question, history), False
            if use_cache:
                conn.execute(
                    "INSERT INTO answer_cache (cache_key, question, model, answer) "
                    "VALUES (%s, %s, %s, %s) ON CONFLICT (cache_key) DO NOTHING",
                    (key, question, model_name(), _to_json(answer)),
                )
        conn.execute(
            "INSERT INTO query_log (session_id, question, tools, latency_s, tokens, cached) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (session_id, question, sorted(answer.tools_used),
             0.0 if cached else answer.latency_s, 0 if cached else answer.tokens, cached),
        )
    return answer, cached
