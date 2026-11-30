# F1 RAG

[![tests](https://github.com/hassanhamid0/f1-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/hassanhamid0/f1-rag/actions/workflows/tests.yml)

A hybrid Retrieval-Augmented Generation (RAG) system that answers natural-language questions
about Formula 1 (2018-2025 seasons). An LLM **routes** each question to the right retrieval
tool:

| Question type | Example | Tool |
|---|---|---|
| Stats, counts, rankings | "How many wins did Verstappen get in 2023?" | **Text-to-SQL** over race results |
| Why / what happened | "Why was the 2021 Belgian Grand Prix so short?" | **Vector search** over race reports |
| Both | "Who won the 2024 Belgian GP, and why was it controversial?" | **SQL + vector search** |

Everything runs on free tools: a local Postgres database, a local embedding model, and a
free-tier LLM.

## Architecture

```mermaid
flowchart LR
    U[User question] --> R{LLM router<br/>tool calling}
    R -->|stats| SQL[Text-to-SQL tool]
    R -->|why / context| VS[Hybrid search tool]
    SQL -->|read-only role| PG[(Postgres<br/>results, qualifying,<br/>standings)]
    VS -->|vector + keyword, RRF| PGV[(pgvector + full-text<br/>Wikipedia chunks)]
    SQL --> R
    VS --> R
    R --> A[Answer + tools used]

    subgraph Ingestion
        J[Jolpica F1 API] --> L1[load_structured] --> PG
        W[Wikipedia] --> C[chunk] --> E[embed<br/>bge-small] --> PGV
    end
```

One Postgres database holds both the structured tables and the vector embeddings (via the
pgvector extension), so there is a single store to run and back up.

## How it works

**Ingestion**
- `f1rag/ingest/load_structured.py` downloads results, qualifying and standings from the
  [Jolpica](https://github.com/jolpica/jolpica-f1) API (pagination, rate limiting, disk cache)
  and upserts them into normalised tables. Re-running it is safe (idempotent).
- `f1rag/ingest/load_text.py` fetches the Wikipedia article for every race and season, splits
  it into chunks along section boundaries, embeds each chunk with
  [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (384 dimensions,
  runs on CPU), and stores the vectors in pgvector with an HNSW index.

**Retrieval tools**
- **Text-to-SQL** (`f1rag/tools/sql_tool.py`): the LLM writes a SELECT query from a schema
  description generated live from Postgres, including column comments such as
  "position NULL = not classified". Queries run with defence in depth:
  1. a database role with SELECT-only grants (writes are rejected by Postgres itself),
  2. a read-only transaction with a 5 s statement timeout,
  3. a single-statement check and a 50-row cap.

  SQL errors are returned to the LLM so it can correct its query.
- **Hybrid search** (`f1rag/tools/vector_tool.py`): combines vector search (BGE embedding of the
  question, cosine similarity via pgvector) with Postgres full-text keyword search, merged by
  Reciprocal Rank Fusion, optionally filtered by season. Keyword search recovers passages with
  rare exact terms that embeddings blur; replaying past eval searches showed better evidence
  with no regressions.

**Router** (`f1rag/agent.py`): an LLM with tool calling decides which tool(s) to call, runs them
in a loop (so it can use both, or retry a failed query), and answers only from tool results.
Every tool call is recorded, so the UI shows its work and the evals can score routing.

**App layer** (`f1rag/service.py`, `app.py`): the Streamlit UI shows the SQL and passages behind
every answer, and charts ranking-style SQL results. Around the agent sit:
- an **exact-match answer cache** (normalised question + model). A semantic cache was rejected
  because "wins in 2023" and "wins in 2024" embed almost identically but have different answers;
- a **global daily token budget** and a **per-session question limit**, protecting the LLM free
  tier (cached answers are still served when the budget runs out);
- a **query log** of tools used, latency, tokens and cache hits for every question.

The agent also recovers from provider-rejected tool calls (e.g. a hallucinated tool name) by
retrying with a correction note, and forces a final answer if it hits its step limit.

## Evaluation

`evals/questions.json` holds questions with verified answers (stats answers were checked
against the database). `python -m evals.run_evals` measures:

- **Routing accuracy**: did the router use the expected tool(s)?
- **Retrieval hit rate**: for text questions, was the right article in the top 5 chunks?
- **Evidence**: did the retrieved *passages* contain the facts the answer needs? Searches are
  deterministic, so the runner replays the model's saved searches locally, at zero token cost.
- **Answer accuracy**: does the answer contain the key facts?

Final results (`gpt-oss-120b` on Groq at default reasoning effort, hybrid search, 1,918
chunks; 30 of the 31 questions ran in one session before the free tier's daily token cap; the
last one, an out-of-scope question, ran the next day and is reported below the table):

| Category | Questions | Routing (needed tools used) | Exact routing | Retrieval hit | Evidence | Answer accuracy | Grounded (judge + human review) |
|---|---|---|---|---|---|---|---|
| Stats (SQL) | 13 | 13/13 | 13/13 | n/a | n/a | 13/13 | 13/13 |
| Why (text) | 11 | 11/11 | 9/11 | 11/11 | 11/11 | 11/11 | 10/11 |
| Both | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| **All** | **30** | **30/30** | **28/30** | **17/17** | **17/17** | **30/30** | **29/30** |

Median latency 1.9 s; about 5,400 tokens per question. The out-of-scope question ("Why do F1
cars throw sparks?", not covered by race reports) is answered correctly with "I don't know"
after two searches (routing 1/1, answer 1/1, 12k tokens). At low effort the model answered it
from memory instead (see below).

How this improved over the first full run (Nov 27): answer accuracy 28/29 -> 30/30, evidence
15/16 -> 17/17, human-reviewed groundedness 27/29 -> 29/30.

What the evals decided:
- **Reasoning effort.** `gpt-oss` "thinks" in hidden tokens. Low effort cut tokens ~25-35% with
  similar accuracy and groundedness, but answered an unanswerable question from model memory
  instead of saying "I don't know", even with a stricter grounding prompt. Default effort is
  kept; low effort is an opt-in setting (`LLM_REASONING_EFFORT`).
- **Ungrounded details.** The evidence metric showed one correct answer (Abu Dhabi 2021) using a
  detail missing from the retrieved passages, i.e. from model memory. Hybrid keyword + vector
  search now retrieves that passage.
- **Groundedness.** An LLM judge (a different model, `qwen3.8-27b`) splits each answer into claims
  and must quote supporting evidence; quotes are verified by string matching. After reviewing
  every flag by hand: **27/29 grounded at default effort, 28/31 at low effort**, roughly equal.
  The judge's remaining false positives are *derived* claims (arithmetic like a 2-point gap, or
  support split between a SQL filter and its result), so flags are reviewed, not counted blindly.
- **Why default effort is kept anyway:** low effort's distinctive failure was answering a question
  the data cannot answer (why cars spark) from model memory, the most damaging error for a
  RAG system.

What the evals changed:
- **Chunking.** The baseline missed a key fact because short chunks ("Race", 291 characters)
  outranked the passages that answered the question: in a tiny chunk the "Article > Section"
  prefix dominates the embedding. Merging short sections cut tiny chunks from 282 to 12 and
  fixed that answer.
- **Agent robustness.** The remaining failure was the model searching repeatedly for a detail
  the question didn't need and hitting the step limit. The agent now makes a final call with
  tools disabled, so it answers from what it found instead of giving up. Capping searches at
  two removed the root cause; the question now passes on the real model.
- **Search cap in code.** On the out-of-scope question the model ignored the prompt's "search
  at most twice" and searched five times, until one request exceeded Groq's 8k tokens-per-minute
  limit and failed. The agent now refuses extra searches itself: a prompt rule is a request, a
  rule in code is a guarantee.
- **The grader itself.** Keyword checks normalise Unicode dashes (an answer saying "safety‑car"
  with a non-breaking hyphen was wrongly marked as failing).

### Tests

`pytest` runs 35 unit and integration tests without calling the LLM: parsing, chunking, the eval
grader, cache keys, the agent loop with a fake LLM client (tool calls, step-limit fallback,
invalid-tool-call recovery), every text-to-SQL safety layer, the answer cache and limits, and hybrid search against a real
Postgres.
GitHub Actions runs them on each push against a `pgvector/pgvector:pg18` service container.

## Running it locally

Requirements: Python 3.12, PostgreSQL 18 with pgvector (`brew install postgresql@18 pgvector`),
and a free [Groq API key](https://console.groq.com/keys).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then add your LLM_API_KEY

createdb f1rag
python -m f1rag.ingest.load_structured     # ~2 min: 2018-2025 results
psql -d f1rag -f sql/readonly_role.sql     # read-only user for LLM-written SQL
python -m f1rag.ingest.load_text           # Wikipedia corpus + embeddings

streamlit run app.py                       # web UI
python -m f1rag.ask "Who won the 2021 Abu Dhabi Grand Prix?"   # or the terminal
python -m evals.run_evals                  # evaluation
pytest                                     # tests (pip install -r requirements-dev.txt)
```

The LLM client uses the OpenAI-compatible API format, so switching provider (Groq, Gemini, ...)
only means changing `LLM_BASE_URL` and `LLM_MODEL` in `.env`.

## Limitations

- Data covers 2018-2025. Sprint races and per-round standings are not stored.
- Text comes only from Wikipedia race and season articles.
- Answer accuracy is checked with keyword matching, which is transparent but strict about
  wording; an LLM-as-judge would handle paraphrases.
- The Groq free tier allows about 200k tokens/day, roughly one full eval run.
