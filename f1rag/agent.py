"""The router: an LLM that decides which retrieval tool(s) to use, then answers from the results.

Flow for one question:
  1. Send the question, a system prompt and the two tool definitions to the LLM.
  2. If the LLM asks to call a tool, run it and send the result back. Repeat (it may call
     the other tool too, or retry a failed SQL query).
  3. When the LLM replies with plain text instead of a tool call, that's the final answer.

Every tool call is recorded in `Answer.tool_calls`, so the UI can show its work and the
evals can check whether the right tool was chosen.
"""

import json
import time
from dataclasses import dataclass, field
from functools import lru_cache

import openai

from f1rag.llm import client, model_name, reasoning_options
from f1rag.tools.sql_tool import describe_schema, run_sql
from f1rag.tools.vector_tool import search_text

MAX_STEPS = 6  # safety limit on LLM <-> tool round trips per question
MAX_SEARCHES = 2  # race-report searches allowed per question (enforced in code, not just asked)
SEARCH_LIMIT_MESSAGE = {"error": f"Search limit reached ({MAX_SEARCHES} per question). Answer "
                                 "from the results you already have, or say you don't know."}

SYSTEM_PROMPT = """You are an expert Formula 1 assistant. Answer questions using ONLY the
results of your tools, never from memory. The data covers the 2018-2025 seasons.

You have two tools:
- query_database: SQL over structured data (results, qualifying, standings). Use it for facts,
  numbers, positions, counts, rankings, comparisons, lap times.
- search_race_reports: semantic search over Wikipedia race reports and season summaries. Use it
  for "why", "how" and "what happened" questions (incidents, strategy, penalties, context).
Use BOTH when a question needs a fact and an explanation.

SQL rules (PostgreSQL):
- Times are stored in milliseconds; convert them to m:ss.sss in your answer.
- Find races by season plus name, e.g. races.name ILIKE '%Italian%'. Circuit ids like 'monza'
  are in races.circuit_id.
- Match drivers by last_name (ILIKE) or driver_id, e.g. 'max_verstappen', 'hamilton'.
- If a query errors, read the error, fix the query and try again.

Answering rules:
- Be concise and direct. Include the key numbers.
- If the tools do not contain the answer, say you don't know. Do not guess.
- Every fact in your answer must appear in the tool results. If you know a detail from memory
  that the results don't mention, leave it out, even if you're confident it's true.
- Search the race reports at most twice per question. If two searches don't find it, the
  answer isn't in the data: say so instead of searching again.
- When you used race reports, end with a plain-text line like "Source: 2021 Abu Dhabi Grand
  Prix (Wikipedia)". Do not use special citation markers or brackets such as 【】.

Database schema:
{schema}"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Run one read-only PostgreSQL SELECT query on the F1 results database.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "A single SELECT query."}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_race_reports",
            "description": "Semantic search over F1 race reports and season summaries. "
                           "Returns the most relevant text passages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "What to search for, e.g. 'Ferrari strategy errors'."},
                    # Models often send null for an optional argument that doesn't apply, and
                    # Groq rejects the whole call if the schema doesn't allow it, so allow null.
                    "season": {"type": ["integer", "null"],
                               "description": "Only search this season (2018-2025). "
                                              "Use null if the question isn't about one season."},
                },
                "required": ["query"],
            },
        },
    },
]


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: object


@dataclass
class Answer:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_s: float = 0.0
    tokens: int = 0  # total LLM tokens used (prompt + completion, all calls)

    @property
    def tools_used(self) -> set[str]:
        return {call.name for call in self.tool_calls}


@lru_cache(maxsize=1)
def system_prompt() -> str:
    return SYSTEM_PROMPT.format(schema=describe_schema())


def run_tool(name: str, arguments: dict) -> object:
    if name == "query_database":
        return run_sql(arguments.get("sql", ""))
    if name == "search_race_reports":
        hits = search_text(arguments.get("query", ""), season=arguments.get("season"))
        return [{"title": h["title"], "text": h["content"]} for h in hits]
    return {"error": f"Unknown tool: {name}"}


MAX_HISTORY_TURNS = 3  # earlier exchanges sent with a follow-up question


def ask(question: str, history: list[tuple[str, str]] | None = None) -> Answer:
    """Answer a question. `history` holds earlier (question, answer) pairs of the conversation,
    so follow-ups like "and in 2024?" can be resolved. Only the text of earlier turns is sent,
    not their tool results, which would multiply the token cost."""
    start = time.perf_counter()
    messages = [{"role": "system", "content": system_prompt()}]
    for past_question, past_answer in (history or [])[-MAX_HISTORY_TURNS:]:
        messages += [{"role": "user", "content": past_question},
                     {"role": "assistant", "content": past_answer}]
    messages.append({"role": "user", "content": question})
    calls: list[ToolCall] = []
    searches = 0
    tokens = 0

    def complete(**options):
        nonlocal tokens
        for attempt in range(2):
            try:
                response = client().chat.completions.create(
                    model=model_name(), messages=messages, tools=TOOLS, temperature=0,
                    **reasoning_options(), **options,
                )
                break
            except openai.BadRequestError as exc:
                # The provider validates tool calls and rejects invalid ones (a made-up tool
                # name, a wrong argument type). Retry once with the error as a correction
                # note: the changed input lets the model fix its call, as it does for SQL errors.
                if attempt == 1 or "tool call validation failed" not in str(exc).lower():
                    raise
                messages.append({"role": "user", "content": (
                    f"Your last tool call was invalid: {exc}. "
                    f"The only tools are: {', '.join(t['function']['name'] for t in TOOLS)}. "
                    "Try again.")})
        tokens += response.usage.total_tokens if response.usage else 0
        return response.choices[0].message

    for _ in range(MAX_STEPS):
        message = complete()
        if not message.tool_calls:  # plain text reply = final answer
            return Answer(message.content or "", calls, time.perf_counter() - start, tokens)

        messages.append(message.model_dump(exclude_none=True))
        for tool_call in message.tool_calls:
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            name = tool_call.function.name
            if name == "search_race_reports" and searches >= MAX_SEARCHES:
                # The prompt asks for at most two searches, but on out-of-scope questions the
                # model ignored it: 5 searches of ~1.7k tokens each grew one request past
                # Groq's 8k tokens-per-minute cap. So refuse in code. Refused calls aren't
                # recorded, so the evals' replay of "what the model saw" stays exact.
                result = SEARCH_LIMIT_MESSAGE
            else:
                searches += name == "search_race_reports"
                result = run_tool(name, arguments)
                calls.append(ToolCall(name, arguments, result))
            messages.append({"role": "tool", "tool_call_id": tool_call.id,
                             "content": json.dumps(result, default=str)})

    # Step limit reached (e.g. the model kept searching for a detail that isn't in the data).
    # Rather than discard everything it found, make one last call with tools disabled so it
    # must answer from the results it already has.
    messages.append({"role": "user", "content": "Answer now using only the tool results above."})
    message = complete(tool_choice="none")
    return Answer(message.content or "", calls, time.perf_counter() - start, tokens)
