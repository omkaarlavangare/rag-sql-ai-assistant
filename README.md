---
title: SQL RAG Assistant
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: mit
short_description: Agentic AI assistant for RAG, SQL and data analytics
---

# AI-Integrated SQL + RAG Assistant

A small Chainlit chat application that answers questions from uploaded Excel
workbooks and policy PDFs. Excel sheets are loaded into a session-local,
in-memory SQLite database; PDF text is embedded with FastEmbed and searched in
a session-local NumPy cosine-similarity store. LangGraph routes each question
to the SQL, retrieval, or general-answer path.

The app supports spreadsheet questions (SQL), policy/document questions (RAG),
questions requiring both sources (hybrid), and general conversation. For
hybrid questions, it retrieves policy facts before generating the SQL query.

## LLM gateway, retries, and timeouts

Planner structured-output calls, SQL generation, and Insight streaming all go
through one process-scoped LLM gateway. It tags calls by purpose, preserves
LangChain responses and stream chunks, and converts provider failures into
safe user-facing messages. Provider response bodies, API keys, and stack traces
are not included in those messages. A provider failure stops that graph path;
it is not retried as an SQL formatting problem.

Automatic SDK retries are disabled for Groq (`max_retries=0`, one initial
attempt). Gemini's LangChain `max_retries` is translated to Google's
`HttpRetryOptions.attempts`, which counts total attempts including the original;
the app sets it to `1`, also meaning one attempt and no retry. SQL generation
still allows two correction retries, but only after a response fails SQL
validation. Authentication, quota, network, timeout, and server failures do
not trigger those correction retries.

`LLM_PROVIDER_TIMEOUT_SECONDS` configures the provider request timeout and
defaults to 10 seconds. Groq's timeout is in seconds; Gemini's `timeout`
argument is in milliseconds. This is separate from
`REQUEST_TIMEOUT_SECONDS` (30 seconds by default), which bounds the complete
graph run. Graph cancellation stops the local async wait, but cannot guarantee
that a provider stops processing or billing a request it already received.
Likewise, cancelling an `asyncio.to_thread` operation does not forcibly stop
its worker thread.

## API usage protection

Every planner, SQL-generation, and Insight call reserves capacity in the
process-scoped LLM gateway before invoking a provider. Defaults are 5 calls per
question, 10 calls in any rolling minute across sessions, and 300 calls per UTC
day across sessions. Failed and cancelled provider attempts, streaming calls,
and SQL correction generations all consume one call. A rejected request does
not invoke a provider or trigger a fallback/retry. The user's question is
limited to 2,000 characters before the graph starts.

These call counters are in memory. An app restart resets the daily and
per-minute totals, and separate app processes or replicas have separate
counters. They are operational safeguards, **not a hard financial or
provider-enforced spending limit**. Set provider-side spending/usage limits
and alerts as well; the provider remains authoritative for billing.

The gateway also opens a 60-second cooldown after rate-limit, quota,
authentication, permission, or model-configuration failures. The cooldown
applies across sessions in this process and prevents repeated requests while
the provider/account may be unavailable.

Model calls have purpose-specific output limits: 512 tokens for planning, 512
for SQL generation, and 1,024 for Insight. Groq receives its `max_tokens`
parameter; Gemini receives `max_output_tokens`. The provider defines how its
model's reasoning tokens interact with those generation limits. No tokenizer
is used to predict input tokens. Instead, the complete serialized prompt,
including history, schema/evidence and structured-output schema, is rejected
if it exceeds `LLM_MAX_INPUT_BYTES` (100,000 UTF-8 bytes by default). This byte
bound is not an exact token count. A daily token budget is therefore not
implemented: reliable pre-request token reservation is unavailable with the
current lightweight dependencies. Output-token limits and call budgets do not
guarantee a maximum bill.

Gateway logs contain purpose, process attempt number, outcome/error category,
duration, and provider token usage when available. They do not include prompts,
provider response bodies, credentials, or document contents. Some structured
provider responses do not expose token usage through LangChain, so those log
fields may be absent.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- A hosted model API key: Groq (default) or Google Gemini

The 14 pinned runtime dependencies are Chainlit, FastEmbed, LangChain Core,
LangChain Google GenAI, LangChain Groq, LangChain Text Splitters, LangGraph,
NumPy, openpyxl, pandas, Plotly, pydantic-settings, pypdf, and SQLGlot. The
`dev` dependency group contains pytest, ReportLab, and Ruff.

## Run locally

```powershell
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY, or choose Gemini as described below.
uv sync
uv run chainlit run app.py
```

For Gemini, set `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.5-flash`, and
`GOOGLE_API_KEY` in `.env`. The default Groq model is
`llama-3.3-70b-versatile`; override it with `LLM_MODEL` if needed.

At chat start, use **Load sample data** or the separate Excel and PDF upload
buttons. You can also attach Excel/PDF files directly to a chat message; files
are ingested before the accompanying question is answered. The bundled samples
can also be regenerated with:

```powershell
uv run python sample_data/make_samples.py
```

Then run the test suite and linter:

```powershell
uv run pytest
uv run ruff check .
```

## Test with Docker locally

Build the image from the repository root, then run it with your local `.env`
file (never commit that file):

```powershell
docker build -t sql-rag-assistant .
docker run --rm -p 7860:7860 --env-file .env sql-rag-assistant
```

Open <http://localhost:7860>, load the bundled sample data, and try the example
questions below. Stop the container with `Ctrl+C`.

## Upload limits

| Limit | Default | Environment variable |
| --- | ---: | --- |
| Excel workbook size | 5 MB | `EXCEL_MAX_SIZE_MB` |
| Excel sheets | 10 | `EXCEL_MAX_SHEETS` |
| Excel data cells across workbook | 100,000 | `EXCEL_MAX_CELLS` |
| Each PDF size | 10 MB | `PDF_MAX_SIZE_MB` |
| PDF files per upload | 3 | `PDF_MAX_FILES` |
| PDF pages across an upload | 100 | `PDF_MAX_PAGES` |
| Extracted PDF text across upload | 1,000,000 characters | `PDF_MAX_TEXT_CHARS` |
| Retrieved PDF chunks | 4 | `RAG_TOP_K` |
| Maximum SQL result rows | 200 | `SQL_MAX_ROWS` |
| SQL execution time | 5 seconds | `SQL_TIMEOUT_SECONDS` |
| LLM calls per question | 5 | `LLM_MAX_CALLS_PER_QUESTION` |
| LLM calls per rolling minute, process-wide | 10 | `LLM_GLOBAL_CALLS_PER_MINUTE` |
| LLM calls per UTC day, process-wide | 300 | `LLM_GLOBAL_CALLS_PER_DAY` |
| User question length | 2,000 characters | `LLM_MAX_QUESTION_CHARS` |
| Serialized prompt size | 100,000 UTF-8 bytes | `LLM_MAX_INPUT_BYTES` |
| Planner / SQL / Insight output | 512 / 512 / 1,024 tokens | `LLM_PLANNER_MAX_OUTPUT_TOKENS`, `LLM_SQL_MAX_OUTPUT_TOKENS`, `LLM_INSIGHT_MAX_OUTPUT_TOKENS` |
| Provider failure cooldown | 60 seconds | `LLM_CIRCUIT_COOLDOWN_SECONDS` |
| Questions per session per 10-minute window | 5 | `MAX_QUESTIONS_PER_WINDOW` |
| Questions per process per 10-minute window | 30 | `GLOBAL_MAX_QUESTIONS_PER_WINDOW` |
| Simultaneous questions across the process | 2 | `MAX_CONCURRENT_QUESTIONS` |
| Simultaneous ingestion operations across the process | 1 | `MAX_CONCURRENT_INGESTIONS` |
| Active sessions per process | 10 | `MAX_ACTIVE_SESSIONS` |
| Idle session expiration | 30 minutes | `SESSION_IDLE_TIMEOUT_SECONDS` |
| Failed password attempts across the process | 5 per 10 minutes | `DEMO_PASSWORD_MAX_FAILURES`, `DEMO_PASSWORD_WINDOW_MINUTES` |

By default, private/custom-upload mode allows Excel and PDF uploads. Set
`PUBLIC_DEMO_MODE=true` to reject arbitrary uploads on the server and use only
the bundled sample data; upload controls are also hidden in this mode. This is
the recommended setting for the public Hugging Face demo. When public-demo
mode is disabled, uploading a new Excel workbook or PDF collection replaces
that session's previous data. Session data, database connections, vectors, and
chat history are isolated. Generated SQL is parsed by SQLGlot and only one
bounded SQLite `SELECT` can execute on a query-only connection.

The public-demo mode does not sandbox document parsers. Before enabling
unrestricted custom uploads for strangers, add parser isolation and further
resource controls; file-size and content limits alone are not a parser
security boundary.

The embedding model is loaded once per app process and reused for inference;
each session still owns separate document vectors and source metadata. Its
inference uses one CPU thread and small batches to limit memory spikes. Excel
data is loaded sheet-by-sheet into one query-only SQLite connection (without
keeping duplicate in-memory database copies). File-size limits alone do not
bound expanded XLSX/PDF contents, so cell and extracted-text caps are enforced
as well. These are per-upload safety bounds, not a guarantee that every
deployment fits a 512 MB memory plan; concurrent sessions each add their own
database, PDF chunks, and vectors.

Question limits, password-attempt throttling, concurrency slots, and active
session limits are process-local. They are shared by sessions handled by one
process, but are not coordinated across multiple workers or replicas and reset
on restart. Excess concurrent work is rejected rather than queued. Idle
sessions are cleaned up after 30 minutes by default, and disconnected sessions
release their data and upload files.

## Deploy to Hugging Face Spaces (Docker)

GitHub remains the only source repository. The `main` branch is deployed
automatically to
[`omkaarhf/rag-sql-ai-assistant`](https://huggingface.co/spaces/omkaarhf/rag-sql-ai-assistant)
after the CI workflow passes Ruff and pytest. Pull requests run CI but never
deploy.

1. Create the Docker Space `omkaarhf/rag-sql-ai-assistant` if it does not
   already exist. The README metadata below declares the Docker SDK and port
   `7860`.
2. Create a Hugging Face access token with write access to this Space and add
   it to the GitHub repository as the Actions secret `HF_TOKEN`. It is used
   only by the deployment job; do not put it in the repository or Space
   runtime settings.
3. Add `GROQ_API_KEY` under the Space's **Settings → Variables and secrets**.
   Add `LLM_PROVIDER`, `LLM_MODEL`, and other application settings there only
   when overriding defaults. For a public sample-data demo, set
   `PUBLIC_DEMO_MODE=true`; this disables custom uploads server-side. Keep
   model API keys in the Space's secret settings, never in GitHub Actions or
   committed files.
4. Push changes to GitHub's `main` branch. Check the CI/CD workflow and the
   Space's build/runtime logs, then test sample data and uploads. The workflow
   stages the committed Git revision and uploads it through the Hugging Face
   Hub API; no additional local Git remote is needed.

The Docker image installs locked dependencies, downloads the FastEmbed model
during image build, runs as a non-root user, and serves Chainlit on port `7860`.
Before making a Space public, inspect its repository for stale secrets,
uploaded files, logs, and runtime artifacts. The CI deployment uses narrowly
scoped deletion patterns for known secret-file and runtime-artifact paths on
future uploads; it has not deleted any remote files as part of this change.
Manually remove any confirmed stale files from the Space repository before
public release. Keep the Space private or set `DEMO_ACCESS_PASSWORD` if you
want an additional password gate. A public app can still use your hosted LLM
API quota.

## Render alternative

Create a free web service from this repository with:

- Build command: `uv sync --frozen --no-dev`
- Start command: `uv run chainlit run app.py --host 0.0.0.0 --port $PORT --headless`

Set `GROQ_API_KEY` (or the Gemini settings) as environment variables in the
service dashboard.

Free hosts may sleep when idle, so the first request can have a cold-start
delay. The first local PDF upload also downloads the embedding model unless it
is already cached. Free-host disks are ephemeral: `logs/app.log` and
`logs/qa_log.jsonl` are local diagnostics and will reset on restart. Set
`LOG_DIR` to change their location.

## Logs

`logs/app.log` records application events and failures with rotating backups,
including privacy-preserving LLM purpose, outcome, duration, and available
provider token usage.
Detailed Q&A logging is disabled by default (`DETAILED_QA_LOGGING=false`) and
is forcibly disabled when `PUBLIC_DEMO_MODE=true`. In private/custom-upload
mode, explicitly enabling it writes each question, plan, generated SQL, result
row count, source names, latency, retry count, and answer to
`logs/qa_log.jsonl`. Treat that file as sensitive and disable this option for
public deployments. Both application and optional Q&A log files rotate at
2 MiB with three backups by default. Safe gateway operational metadata is
logged without prompts, provider bodies, credentials, or document excerpts.

## Hardening and polish

The app now includes:

- Per-session and process-wide question admission limits: 5 per session and
  30 process-wide questions per 10 minutes by default.
- Process-wide bounds of 2 simultaneous questions, 1 ingestion, and 10 active
  sessions; work over these limits is rejected rather than queued.
- Request timeout protection for graph execution, so a slow or stalled model call fails gracefully.
- Clear-data and starter-question actions in the UI.
- Optional demo access gate via `DEMO_ACCESS_PASSWORD`.
- A small evaluation script at `evals/run_evals.py` for route smoke checks against the bundled sample files.

```mermaid
flowchart TD
    A[User message] --> B[Planner]
    B --> C{Route}
    C -->|sql| D[SQLite executor]
    C -->|rag| E[PDF retrieval]
    C -->|hybrid| F[PDF retrieval -> SQL executor]
    C -->|general| G[Helpful fallback]
    D --> H[Insight]
    E --> H
    F --> H
    G --> H
    H --> I[Chainlit stream + logs]
```

### Example prompts

- `What were the top 5 products by total revenue in 2025?`
- `What is the return window for electronic products, and how long does refund processing take?`
- `How many laptops purchased in 2025 were still covered under the company warranty as of November 30, 2026?`

### Deterministic sample-data answer key

The bundled Northstar Electronics workbook is synthetic and fixed-seed. It has
1,500 orders from January 2024 through November 2026, 30 products, 200
customers, and 100 return records. `orders.revenue` is merchandise revenue
after membership discounts but before shipping and refunds; monetary values
are USD.

| Starter route | Expected answer |
| --- | --- |
| SQL — top products by total revenue in 2025 | Aster Pro Smartphone — **$48,246.10**; Polaris Pro 16 Laptop — **$46,414.20**; Vega Business 13 Laptop — **$42,217.50**; Aurora 14 Laptop — **$36,706.60**; Nova Fold Smartphone — **$36,689.40**. |
| RAG — electronics returns and refund timing | Returns are allowed within **30 calendar days after delivery** (delivery day is day zero); approved refunds are processed within **7 business days**. These rules appear on policy pages 1 and 2, respectively. |
| Hybrid — laptops purchased in 2025 still under warranty on November 30, 2026 | **153 laptop units across 79 purchase transactions.** The policy gives laptops 24 months from purchase; `orders.order_date` is the purchase date. |

Additional locally verified policy/data scenarios: **55 of 100** return records
meet the date and condition requirements for a standard return (70 requests
arrive within the 30-day deadline; 30 are late); **700 of 1,500** orders meet
the USD 500 free-shipping threshold, while all 800 below-threshold orders have
the USD 12.95 fee. The PDF states the eligibility rules and the workbook
contains the dates, order values, and return-condition fields needed to check
them.

### Evaluation script

```powershell
uv run python evals/run_evals.py
```

### Demo access gate

Set `DEMO_ACCESS_PASSWORD` in `.env` to require a password before users can ask a question. Leave it empty to keep the demo open. Failed password attempts are throttled across sessions in the current process. The bundled-data public demo is selected separately with `PUBLIC_DEMO_MODE=true`; it does not require a password.

## Current limitations

- The app still relies on a hosted model API key for the planner and insight steps.
- The in-memory database, vector store, and chat history disappear when the session ends or the server restarts.
- Application admission limits and the LLM gateway budget are not coordinated across processes, persistently stored, or provider-enforced billing caps; restarts reset them. Configure provider-side spending limits and alerts.
- Custom uploads are disabled in public-demo mode, but unrestricted uploads need parser sandboxing before being exposed to strangers.
- Uploaded data remains memory-resident while its session is active; large datasets or several concurrent sessions may exceed small free-tier memory limits. The default cell/text caps reduce this risk but should be tuned to the host's measured headroom.
- Free-host disk is ephemeral; logs and any local caches reset after restart.
