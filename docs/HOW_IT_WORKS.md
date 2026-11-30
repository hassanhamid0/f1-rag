# How F1 RAG Works

A complete guide to this project: the concepts behind it, what every file does, and how to
run, change and debug it. No prior RAG knowledge assumed.

---

## Part 1: The concepts

### What problem does RAG solve?

A large language model (LLM) like Llama or GPT learns from text up to a cutoff date, and it
stores that knowledge loosely. Ask it "How many races did Hamilton win from 2018 to 2025?"
and it may answer confidently and wrongly. This is called **hallucination**.

**Retrieval-Augmented Generation (RAG)** fixes this by splitting the job in two:

1. **Retrieval:** find the relevant facts in *our own* data (a database, documents).
2. **Generation:** give those facts to the LLM and ask it to answer *only from them*.

The LLM stops being a memory and becomes a reader and writer: it understands the question,
reads the evidence we hand it, and writes the answer. Our data is the source of truth.

> Terminology: this is a **RAG system** or **RAG pipeline**, not a "RAG model". The models
> (LLM, embedding model) are components inside it.

### Why "hybrid"?

F1 questions come in two shapes, and each needs a different kind of retrieval:

| Shape | Example | Best data source | Retrieval method |
|---|---|---|---|
| Precise facts, numbers | "How many poles did Verstappen get in 2023?" | Tables of results | **Text-to-SQL** |
| Explanations, events | "Why was the 2021 Belgian GP so short?" | Written race reports | **Vector search** |

Vector search is bad at counting (it finds *similar text*, it can't add up 22 race results).
SQL is useless for "why" questions (the database has no explanations). So we use both, and
let the LLM choose. This choice is the **router**, the core of the project.

### Text-to-SQL

The LLM is shown a description of our database tables and writes a SQL query that answers
the question. We run the query and give the LLM the rows.

```
Question:  How many wins did Verstappen get in 2023?
LLM writes: SELECT COUNT(*) FROM results r JOIN races ra ON r.race_id = ra.race_id
            WHERE ra.season = 2023 AND r.driver_id = 'max_verstappen' AND r.position = 1
Rows:      [[19]]
Answer:    Max Verstappen won 19 races in 2023.
```

Two things make or break it:
- **Schema description quality.** The LLM only knows what we tell it. Our tables have
  `COMMENT ON` notes ("position NULL means not classified") that are sent to the LLM.
- **Safety.** We're running code written by an AI against our database. See
  [Safety layers](#text-to-sql-safety-layers) below.

### Embeddings

An **embedding** is a list of numbers (a *vector*) that represents the *meaning* of a piece
of text. An embedding model is trained so that texts with similar meanings get vectors that
point in similar directions.

```
"Grosjean's car caught fire after hitting the barrier"  -> [0.02, -0.11, 0.37, ... 384 numbers]
"What happened in Grosjean's crash?"                    -> [0.03, -0.09, 0.35, ...]  (close!)
"Mercedes won the constructors' title"                  -> [-0.21, 0.40, 0.05, ...]  (far)
```

This lets us search by meaning, not keywords: "Why did Ferrari struggle?" can find a passage
about "a strategy blunder cost Leclerc the lead" even though no words overlap.

We use **`BAAI/bge-small-en-v1.5`**: free, open-source, runs on a laptop CPU, 384 numbers per
text, and one of the best small models for retrieval. BGE models expect questions to start
with an instruction (`"Represent this sentence for searching relevant passages: "`), while
documents are embedded as-is. That's handled in `f1rag/embeddings.py`.

### Cosine similarity

To compare two vectors we measure the angle between them. **Cosine similarity** is 1 when they
point the same way (same meaning), around 0 when unrelated. pgvector's `<=>` operator gives
cosine *distance* = 1 - similarity, so "most similar" = `ORDER BY embedding <=> query LIMIT 5`.

We **normalise** every vector to length 1 when we create it, which makes cosine similarity the
same as a simple dot product (faster, and consistent).

### Chunking

We don't embed whole Wikipedia articles, we split them into **chunks** of a few paragraphs:

- **Precision:** one vector for a whole article blurs together qualifying, the race, and the
  aftermath. A chunk about just the last-lap restart matches a restart question much better.
- **Prompt size:** we send the top 5 chunks to the LLM. Whole articles wouldn't fit well.

Trade-off: chunks that are **too small** lose context ("He retired on lap 12": who?); **too
big** and they dilute the match. Our choices (`f1rag/ingest/chunking.py`):
- Split on **section headings** first, so a chunk never mixes "Qualifying" and "Race".
- Pack whole **paragraphs** up to **1,200 characters** (~250-300 tokens). Never split mid-sentence.
- **Prefix each chunk** with its article and section: `"2024 Italian Grand Prix > Race: ..."`.
  This restores the context a lone paragraph is missing, for both the embedding and the LLM.
- **Skip** sections with no prose (references, results tables, external links) and leftover
  table footnotes (lines starting with `^`).
- **Merge tiny sections** (under 400 characters) into the next section. We learned this from the
  evals: a 150-character chunk is mostly its "Title > Section:" prefix, so its embedding just
  means "this race" and it outranks the chunks that actually answer the question.

Known limitation: the embedding model reads at most 512 tokens (~2,000 characters), so the end of
an unusually long single paragraph isn't represented in its vector.

### Vector database and the HNSW index

A **vector database** stores embeddings and finds the nearest ones to a query vector quickly.
We use **pgvector**, an extension that adds a `VECTOR` column type to ordinary Postgres. So one
database holds both our SQL tables and our embeddings.

Comparing the query against every chunk (exact search) is fine for a few thousand chunks, but
gets slow at millions. An **HNSW index** (Hierarchical Navigable Small World) builds a graph
of vectors that lets search jump quickly toward the nearest neighbours. It's *approximate*
(it could occasionally miss the true closest match) but extremely accurate in practice.

### Hybrid search: vector + keyword, merged with RRF

Vector search matches *meaning*, but can blur away rare exact words ("unlap", "Masi"). Keyword
search (Postgres **full-text search**) is the opposite: precise on exact words, blind to synonyms.
We run both and merge them:

- **Keyword half:** each chunk has a `content_tsv` column, a `tsvector` (its words stemmed,
  stop-words removed, e.g. "protested" -> "protest"), kept in sync automatically as a generated
  column and indexed with GIN. The query matches chunks containing *any* of its words, ranked by
  `ts_rank` (more and rarer matching words = higher).
- **Reciprocal Rank Fusion (RRF):** take the top 20 from each list; a chunk scores
  `1 / (60 + rank)` in each list it appears in; add them up; return the top 5. A chunk near the
  top of *either* list rises; near the top of *both* rises most. RRF only uses ranks, so we never
  have to compare a cosine similarity with a keyword score (different scales).

Measured by replaying 44 saved searches from past eval runs (no LLM tokens): evidence improved
41 -> 42 with no regressions. It fixed the Abu Dhabi 2021 case, where vector search missed the
passage about un-lapping cars that keyword search found.

### Tool calling (how the router works)

Modern LLMs support **tool calling** (also called function calling). We describe tools to the
LLM in JSON: name, purpose, arguments. Instead of answering directly, the LLM can reply:
"call `query_database` with `sql = ...`". Our code runs the tool and sends back the result.
The LLM then calls another tool or writes the final answer.

```
question -> LLM -> "call query_database(...)" -> our code runs it -> rows back to LLM
             LLM -> "call search_race_reports(...)" -> chunks back to LLM
             LLM -> final answer (text)
```

This loop of *think, act, observe* is what's called an **agent**. Routing is done by the
LLM reading the tool descriptions and system prompt, not by hard-coded if/else rules, which is
why it can handle "both" questions and retry a failed SQL query on its own.

The LLM decides *what* to do, but hard limits live in code, because the model doesn't always
follow the prompt. `agent.py` allows at most 6 LLM <-> tool round trips (`MAX_STEPS`) and 2
race-report searches per question (`MAX_SEARCHES`). A third search gets a short "search limit
reached" reply instead of passages. Without this, the model once searched five times on a
question the data can't answer, and the growing conversation went over Groq's per-minute
token limit.

### Evals

An LLM system can't be unit-tested like normal code: the same question can produce different
wording, and a prompt tweak that fixes one question can break another. **Evals** are a fixed
set of questions with known answers that we run automatically and score, so every change
(prompt, chunk size, model) is *measured* rather than guessed. We score three things separately,
so when something fails we know which part broke:

| Metric | Question it answers | Tests |
|---|---|---|
| Routing accuracy | Did it use the right tool(s)? | the router |
| Retrieval hit rate | Was the right article in the top 5 chunks? | embeddings + chunking |
| Evidence | Did the retrieved passages contain the needed facts? | chunks actually retrieved |
| Answer accuracy | Does the answer contain the key facts? | the whole pipeline |

**Evidence vs. retrieval.** Retrieval only checks the right *article* came back; evidence checks
the retrieved *passages* contain the facts. Vector search is deterministic, so the runner
replays the model's saved searches locally (no LLM tokens). An answer that's correct but whose
evidence is missing came from the model's memory: that's how we caught an ungrounded detail in
the Abu Dhabi 2021 answer. (Replaying is only valid while the corpus is unchanged since the run.)

Routing is reported two ways. **Routing (recall)** asks whether every *needed* tool was used;
missing one means missing information, so it's the one that matters. **Exact routing** asks
whether *only* the needed tools were used; an extra call isn't wrong, it just adds latency.

**Groundedness (LLM-as-judge)** (`evals/judge.py`). Keyword checks confirm a fact is *present*,
not that every detail is *supported*. The judge is a second LLM that reads the question, the
answer and the exact evidence the system saw, and lists unsupported claims:
- The evidence is rebuilt offline by re-running the saved SQL and replaying the saved searches
  (with the retrieval mode the run used), so judging never re-runs the system.
- It uses a **different model** (`qwen3.8-27b`) than the one answering, because a model grading
  its own work tends to agree with itself (and it draws on that model's separate daily quota).
- It was **validated first**: it flagged both known leaks (the sparks answer, the Abu Dhabi
  un-lapping detail) and passed answers known to be grounded. A grader you haven't checked is
  just another source of error.
- **Version 1 was noisy.** It just listed "unsupported claims", and spot-checks found false
  positives (it flagged "the red flag was caused by Leclerc's crash" although the evidence says
  exactly that: the support was buried in long evidence).
- **Version 2 must show its work.** It splits the answer into claims and *quotes* the evidence
  for each one. Our code then checks every quote really is in the evidence (plain string
  matching; quotes trimmed with "..." must have every fragment present). A claim counts as
  supported only with a verified quote, so the judge can neither overlook support (it has to
  look for a quote) nor invent it (fake quotes fail the check). SQL rows are shown as
  `column=value` lines so they can be quoted exactly.
- **Version 3 handles derived claims.** Some correct claims can't be quoted: arithmetic ("a gap
  of 2 points" = 423 - 421) or a SQL filter plus its result ("fastest lap" from
  `WHERE fastest_lap_rank = 1`). The judge may mark these as derived and list their inputs, but
  **every input must be quoted from the SQL part of the evidence**. Text claims must be quoted
  directly: when derivations from passages were allowed, the judge "derived" an invented detail
  from real but irrelevant sentences. (Inputs are verified; the arithmetic itself is not.)
- Remaining limits: a verified quote proves the text *exists*, not that it fully *proves* the
  claim (e.g. "dropped to the back of the field" was accepted from "emerging in 14th"); and a
  compound text claim supported by two separate passages gets flagged, because each text claim
  gets one quote (allowing several would reopen the loophole above).
  So read the flagged claims rather than trusting the number alone. After reviewing every
  flag: default effort 27/29 grounded, low effort 28/31.
- Run it with `python -m evals.judge evals/results/<run>.json` (writes `<run>.judge.json`).

Two lessons from building them:
- **Read the failures before trusting the score.** One "wrong" answer was correct: the model
  wrote "safety‑car" with a Unicode non-breaking hyphen, which the keyword check missed. The
  grader now normalises dashes, spaces and curly apostrophes ("I don’t know"). Evals have
  bugs too.
- **Don't tune the system to one test question** (overfitting to the eval). Fix causes that
  explain a pattern of failures, then check the whole set didn't get worse.

### What runs where (and what touches the internet)

| Component | Runs where | Talks to the internet? |
|---|---|---|
| Postgres (SQL tables + vector chunks) | your machine | no |
| Embedding model (bge-small) | your machine (CPU) | only to download the model once |
| Ingestion scripts (Jolpica, Wikipedia) | your machine | yes, **only when building the database**; responses are cached in `data/raw/` |
| The LLM (`gpt-oss-120b`) | **Groq's servers** | yes: the one network call per question |

So at question time, **nothing is looked up on the web.** Every fact comes from your database.
The only thing sent over the internet is the conversation with the LLM: the question, the tool
descriptions, and the rows/passages our tools retrieved.

**Groq vs. the LLM.** Groq is a hosting company, not a model. A 120-billion-parameter model is
far too big for a laptop, so Groq runs it on their hardware and lets us call it over an API;
the API key identifies our (free) account so they can apply rate limits.

**Why "OpenAI" appears (twice, unrelated):**
1. The `openai` **Python package** is used as a generic client. OpenAI's API format became an
   industry standard that Groq, Gemini and others also accept, so we point that package at
   Groq's URL (`LLM_BASE_URL`). That's what makes the provider swappable.
2. The **model** `gpt-oss-120b` was released by OpenAI as *open weights* (anyone can download and
   run it). Groq hosts a copy. No OpenAI account is involved and nothing is sent to OpenAI.

**The LLM never touches the database.** An LLM can only read and write text. It *asks* for a
tool to be run ("run this SQL"); *our code* decides whether to run it, runs it on our database
(as the read-only user), and sends back the result. That's why the safety controls live in our
code and database, not in the prompt.

**Does it mix its own knowledge with our data?** The intended split:

| LLM's training is used for | Our data is used for |
|---|---|
| understanding the question, F1 vocabulary ("Monza" = Italian GP, "pole" = P1 in qualifying) | **all facts**: results, numbers, what happened and why |
| writing SQL, choosing tools, writing the answer | |

That split is enforced by the system prompt ("answer using ONLY the results of your tools"), not
technically, so some leakage is possible. The sparks question shows it working: the model knew the
answer (titanium skid blocks) but said "I don't know" because the data doesn't cover it. Measuring
whether answers contain *only* retrieved facts is called a **groundedness** check, a planned eval.

---

## Part 2: The project, file by file

```
f1-rag/
├── app.py                      Streamlit chat UI
├── sql/
│   ├── schema.sql              all tables, the vector column, the HNSW index, LLM-facing comments
│   └── readonly_role.sql       SELECT-only database user for LLM-written SQL
├── f1rag/
│   ├── config.py               reads settings from .env
│   ├── db.py                   opens database connections
│   ├── embeddings.py           the embedding model (documents vs. queries)
│   ├── llm.py                  LLM client (any OpenAI-compatible provider)
│   ├── agent.py                THE ROUTER: system prompt, tool definitions, tool-calling loop
│   ├── service.py              what the UI calls: answer cache, usage limits, query log
│   ├── ask.py                  ask a question from the terminal
│   ├── tools/
│   │   ├── sql_tool.py         schema description for the LLM + safe query execution
│   │   └── vector_tool.py      hybrid search (vector + keyword, RRF) over text chunks
│   └── ingest/                 one-off scripts that fill the database
│       ├── jolpica.py          F1 results API client (pagination, rate limits, cache)
│       ├── load_structured.py  API JSON -> results/qualifying/standings tables
│       ├── wikipedia.py        Wikipedia article fetcher (cache, rate limits)
│       ├── chunking.py         article -> chunks
│       └── load_text.py        fetch -> chunk -> embed -> store in pgvector
├── tests/                      pytest: unit tests + SQL-safety integration tests (no LLM calls)
├── .github/workflows/tests.yml CI: runs the tests on every push against Postgres + pgvector
├── evals/
│   ├── questions.json          eval questions with verified answers
│   ├── run_evals.py            runs them and prints the scores
│   ├── judge.py                LLM-as-judge groundedness check on a saved run
│   └── results/                one JSON file per eval run
└── data/raw/                   cached API responses (gitignored)
```

### The database

| Table | One row per | Key columns |
|---|---|---|
| `races` | Grand Prix | `race_id`, `season`, `round`, `name`, `circuit_id`, `race_date` |
| `results` | driver per race | `position` (NULL = not classified), `grid` (0 = pit lane), `points`, `status`, `fastest_lap_rank`, `fastest_lap_time_ms` |
| `qualifying` | driver per race | `position`, `q1_time_ms`, `q2_time_ms`, `q3_time_ms` |
| `driver_standings` / `constructor_standings` | entry per season | final `position`, `points`, `wins` |
| `drivers`, `constructors`, `circuits` | entity | IDs like `max_verstappen`, `red_bull`, `monza` |
| `text_chunks` | chunk of a Wikipedia article | `title`, `season`, `round`, `section`, `content`, `embedding VECTOR(384)` |

Design notes:
- **Normalised**: names live once in `drivers` etc.; other tables reference them by ID.
- **Times in milliseconds** (integers), so comparisons and `MIN()` are trivial. The LLM
  formats them back to `1:30.275` in answers.
- **Upserts everywhere** (`INSERT ... ON CONFLICT DO UPDATE`) so ingestion is idempotent:
  re-running gives the same result, never duplicates.

### Free-tier protection: cache, limits and logging (`f1rag/service.py`)

The UI calls `answer_question()`, which wraps the agent:

1. **Exact-match answer cache** (`answer_cache` table). The key is a hash of the model name plus
   the *normalised* question (lowercase, punctuation and extra spaces removed), so
   "How many WINS...??" and "how many wins..." share an answer. Cached answers cost 0 tokens
   and still show their SQL and passages. *Why not a semantic cache* (matching similar
   questions by embedding)? Because "wins in 2023" and "wins in 2024" have almost identical
   embeddings but different answers: a semantic cache would confidently serve the wrong one.
2. **Limits.** A *global daily token budget* (`DAILY_TOKEN_BUDGET`, default 180k of Groq's 200k)
   protects the quota however many people use the app. A *per-session limit* (10 questions per
   10 minutes) stops one person using it all. Streamlit has no logins, so "session" = browser
   tab; a refresh gets a new one, which is why the global budget is the real safeguard.
3. **Query log** (`query_log` table). Every question with tools used, latency, tokens and
   whether it was cached. Useful queries:
   `SELECT COUNT(*), AVG(latency_s), SUM(tokens) FROM query_log WHERE NOT cached;`

4. **Conversation memory.** The UI passes the last 3 exchanges (questions and final answers,
   not tool results, which would multiply tokens) so follow-ups like "And in 2024?" work.
   Follow-ups **skip the cache** both ways: "And in 2024?" means something different in every
   conversation, so caching it by its text would serve wrong answers.

The evals call `agent.ask()` directly, so they always measure the real system, never the cache.
**After changing prompts, data or chunking, clear the cache** (`TRUNCATE answer_cache;`) or old
answers will keep being served.

### Tests and CI

`tests/` holds tests that never call the LLM, so they're free, fast and deterministic:
- **unit tests**: lap-time parsing, chunking rules, the eval grader, cache-key normalisation,
  and the agent loop driven by a *fake* LLM client (scripted replies) to test tool calls, the
  step-limit fallback, the search cap and recovery from invalid tool calls;
- **integration tests** (`test_sql_safety.py`): every safety layer against a real Postgres.
  Skipped automatically if no database is reachable.

**CI** (`.github/workflows/tests.yml`): on every push, GitHub starts a Linux machine plus a
Postgres + pgvector container, installs the project, creates the schema and read-only role,
runs the `ruff` linter, then `pytest`. The badge at the top of the README shows the latest result.

**Tests vs. evals:** tests check *code behaves as written* (deterministic, pass/fail). Evals
measure *how good the AI system's answers are* (statistical, scored). You need both.

### Text-to-SQL safety layers

| Layer | What it stops | Where |
|---|---|---|
| `f1rag_reader` role with SELECT-only grants | Any write (DROP, DELETE, UPDATE), enforced by Postgres itself | `sql/readonly_role.sql` |
| Read-only transaction | Writes, even if permissions were misconfigured | `sql_tool.run_sql` |
| 5-second `statement_timeout` | Runaway queries | `sql_tool.run_sql` |
| Single-statement check | `SELECT 1; DELETE ...` tricks | `sql_tool.run_sql` |
| 50-row cap | Huge results flooding the LLM prompt | `sql_tool.run_sql` |

The role is the layer that matters: the others are backup. This idea, called
**defence in depth**, means no single mistake can cause damage. SQL *errors* are returned to the
LLM instead of crashing, so it can read "column does not exist" and fix its own query.

---

## Part 3: The life of one question

**"Where did Hamilton finish at the 2021 Abu Dhabi Grand Prix, and why was it controversial?"**

1. `agent.ask()` builds the messages: the **system prompt** (rules + live schema description)
   and the user's question, plus the two **tool definitions**.
2. The LLM recognises a fact ("where did he finish") and calls
   `query_database("SELECT race_id FROM races WHERE season = 2021 AND name ILIKE '%Abu Dhabi%'")`.
3. `sql_tool.run_sql` executes it as the read-only user and returns `{"rows": [["140"]]}`.
4. The LLM calls `query_database` again for Hamilton's result in race 140: **position 2**.
5. It recognises an explanation is needed ("why controversial") and calls
   `search_race_reports(query="2021 Abu Dhabi Grand Prix controversy Hamilton", season=2021)`.
6. `vector_tool.search_text` embeds the query, takes the top 20 chunks by meaning and the top 20
   by keywords (2021 only), fuses them with RRF, and returns the best 5: passages about Michael
   Masi's safety-car decisions and Mercedes' protest.
7. The LLM writes the answer from those results and names the source article.
8. `ask()` returns an `Answer` with the text, every tool call, and the latency (about 8 s).
   The UI shows it with a "How I answered this" panel.

---

## Part 4: Running and changing it

### Everyday commands

```bash
source .venv/bin/activate                      # use the project's Python environment
brew services run postgresql@18                # start Postgres (if it's not running)

streamlit run app.py                           # web UI at http://localhost:8501
python -m f1rag.ask "Who won the 2019 German Grand Prix?"
python -m evals.run_evals                      # full eval (~16 min, ~100k tokens)
pytest                                         # tests (no LLM, ~6 s)
ruff check .                                   # lint (style + likely bugs)
python -m evals.run_evals --only sql           # one category
python -m evals.run_evals --ids vec-08 both-04 # specific questions
python -m evals.run_evals --rescore evals/results/<file>.json   # re-grade a saved run, no LLM calls
python -m evals.judge evals/results/<file>.json   # groundedness check with a judge LLM
psql -d f1rag                                  # explore the database by hand
```

### Common changes

| I want to... | Do this | Then |
|---|---|---|
| Add seasons | `python -m f1rag.ingest.load_structured --start 2014 --end 2017` | `python -m f1rag.ingest.load_text` |
| Change chunk size or strategy | edit `f1rag/ingest/chunking.py` | re-run `load_text` (replaces old chunks), then evals |
| Change the LLM | set `LLM_MODEL` (and `LLM_BASE_URL`, `LLM_API_KEY`) in `.env` | run evals to compare |
| Change reasoning effort | set `LLM_REASONING_EFFORT=low` (or medium/high) in `.env`. Measured: low saves ~25-35% tokens but answers out-of-scope questions from memory | run evals: compare accuracy, evidence, the "I don't know" question *and* tokens |
| Change the embedding model | edit `MODEL_NAME` + `DIMENSIONS` in `embeddings.py` and `VECTOR(384)` in `schema.sql` | drop `text_chunks`, re-run `load_text`, evals |
| Improve routing or answers | edit `SYSTEM_PROMPT` / tool descriptions in `agent.py` | run evals, then `TRUNCATE answer_cache;` |
| Add an eval question | add to `evals/questions.json` (verify the answer with SQL first!) | run evals |

**Always re-run the evals after a change** and compare with the previous file in
`evals/results/`. That's the point of having them.

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `connection to server on socket ... failed` | Postgres isn't running | `brew services run postgresql@18` |
| `extension "vector" is not available` | pgvector not built for your Postgres version | Homebrew pgvector supports Postgres 18/19 |
| `429 Too Many Requests` during ingestion | API rate limit | the code waits and retries; cached responses aren't re-fetched |
| `The model ... does not exist` | provider retired the model | pick one from the provider's model list, set `LLM_MODEL` |
| `... is not set` | missing value in `.env` | compare with `.env.example` |
| `429 ... tokens per day (TPD)` from Groq | free tier daily cap (~200k tokens, about one full eval run) | wait (it's a rolling 24 h window) or use `--ids` / `--only` for smaller runs; partial results are saved |
| `413 Request too large ... tokens per minute (TPM)` from Groq | one request (the whole conversation so far) is over the 8k tokens-per-minute limit, usually after many searches | check `MAX_SEARCHES` in `agent.py` is enforced; fewer or shorter passages (`k` in `search_text`) also shrink requests |
| `Tool call validation failed ... did not match schema` | the model sent an argument the tool schema doesn't allow (e.g. `null` for an optional field) | loosen the schema in `TOOLS` in `agent.py` (optional fields should allow `null`) |
| Answer is "I don't know" for a general F1 question | the corpus only has race and season reports, so there's nothing on how cars work | expected behaviour (grounding); add technical articles to the corpus to cover it |
| `permission denied for table ...` from SQL tool | table not granted to `f1rag_reader` | add it to `sql/readonly_role.sql`, re-run it |

---

## Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation: retrieve relevant data, then have an LLM answer from it |
| **LLM** | Large language model (here: `gpt-oss-120b` served by Groq) |
| **Embedding** | A vector of numbers representing a text's meaning |
| **Vector search** | Finding the stored vectors closest to a query vector (semantic search) |
| **Cosine similarity** | Similarity of two vectors by angle; 1 = same direction |
| **Chunk** | A passage of a document, the unit we embed and retrieve |
| **pgvector** | Postgres extension adding a vector column type and similarity search |
| **HNSW** | Graph-based index for fast approximate nearest-neighbour search |
| **Text-to-SQL** | An LLM writing SQL from a natural-language question |
| **Tool calling** | An LLM requesting that our code run a named function with arguments |
| **Agent** | An LLM in a loop that calls tools and uses their results |
| **Router** | The part that decides which retrieval method(s) a question needs |
| **System prompt** | Instructions sent to the LLM before the user's message |
| **Grounding** | Making the LLM answer from supplied evidence rather than memory |
| **Hallucination** | An LLM stating something false with confidence |
| **Eval** | A scored test set for measuring an LLM system's quality |
| **Reasoning model** | An LLM that "thinks" in hidden tokens before answering (gpt-oss); more thinking = more tokens |
| **Answer cache** | Saved answers returned for repeated questions without calling the LLM |
| **Groundedness** | Whether an answer contains only facts supported by the retrieved data |
| **LLM-as-judge** | Using a second LLM to grade answers (here: list unsupported claims) |
| **Idempotent** | Running something twice has the same effect as running it once |
| **Upsert** | Insert a row, or update it if it already exists |
| **Hybrid search** | Combining vector (meaning) and keyword (exact words) search |
| **Full-text search** | Postgres keyword search over stemmed words (`tsvector` / `tsquery`) |
| **RRF** | Reciprocal Rank Fusion: merge ranked lists by summing 1/(60 + rank) |
| **Top-k** | The k best matches returned by a search (here k = 5) |
