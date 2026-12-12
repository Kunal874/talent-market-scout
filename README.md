# Talent Market Scout

Turn a hiring request into a short, evidence-backed market brief. The CLI asks for missing scope, searches live Greenhouse job boards through a model-selected tool, and writes the same validated brief as JSON and Markdown.

## Quick start

Install Python 3.12 and [Ollama](https://ollama.com/download). Start the Ollama app or run `ollama serve` in a separate terminal if it is not already running. The default Qwen3 model download is about 2.5 GB. The default configuration uses local inference and public, read-only Greenhouse job endpoints. It requires internet access to fetch postings and uses no API keys.

Windows PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python -m scout --check
.\.venv\Scripts\python -m scout 'Data Scientist, New York'
```

macOS or Linux, from the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
ollama pull qwen3:4b-instruct
.venv/bin/python -m scout --check
.venv/bin/python -m scout 'Data Scientist, New York'
```

The check verifies a Greenhouse response, validated model output, and a native model tool call. If the Ollama check fails, confirm that Ollama is running, the model is downloaded, and `OLLAMA_BASE_URL` points to its server. A model override must support both tools and structured JSON output.

| Configuration | Purpose |
| --- | --- |
| `OLLAMA_MODEL` | Ollama model tag. Defaults to `qwen3:4b-instruct`. |
| `OLLAMA_BASE_URL` | Address of the Ollama server. Defaults to `http://localhost:11434`. |
| `GREENHOUSE_BOARDS` | Ordered comma-separated public board tokens. The default eight employers emphasize technology roles. |

## Run it

```powershell
.\.venv\Scripts\python -m scout 'Engineer, United States' --output .scout-run/ambiguous
.\.venv\Scripts\python -m scout 'Software Engineer, New York' --seniority senior --arrangement hybrid --currency USD
```

For the ambiguous example, answer `Software Engineer` and `New York`. The same CLI session resumes the run. The default output directory is `.scout-run/`. Both `brief.md` and `brief.json` contain the resolved request, evidence, search activity, and any clarifying answers. Each run can take a minute or more depending on model speed, job volume, and network response times.

The repo contains two captured live runs with [sample notes](samples/README.md). See the [clear brief](samples/clear/brief.md), [clear JSON](samples/clear/brief.json), [ambiguous brief](samples/ambiguous/brief.md), and [ambiguous JSON](samples/ambiguous/brief.json).

## Graph

```mermaid
flowchart TD
    S([Start]) --> I[Intake]
    I -->|Clear| P[Plan search]
    I -->|Ambiguous| H[Clarify and pause]
    H -->|Resolved on resume| P
    H -->|Still vague| A[Analyze available evidence]
    P --> F[Call jobs tool and deduplicate]
    F -->|Below target with retry left| B[Broaden search]
    B --> P
    F -->|Target met or retries used| A
    A --> W[Write validated brief]
    W --> E([End])
```

| State fields | Purpose |
| --- | --- |
| `request`, `as_of`, `preferences` | Original wording, reference date, and resolved role, location, seniority, work arrangement, and currency. |
| `questions`, `scope_ready` | Clarification prompts and answers, plus whether there is enough scope to search. |
| `plan`, `attempt` | Allowed title variants, dates, target sample size, and the zero-based search round. |
| `postings`, `searches` | Deduplicated source data and per-query history, including model selection or fallback. |
| `skills`, `metrics` | Verified mentions per posting and deterministic aggregate statistics. |
| `notes`, `brief` | Warnings and assumptions, followed by the final Pydantic brief. |

The graph compiles with `InMemorySaver`. The CLI gives each run a fresh `thread_id` and sends `Command(resume=answers)` with that same ID after `interrupt()` pauses. No provider calls take place inside the clarification node. A vague answer yields an evidence-limited brief and records the unresolved scope.

The model chooses up to two bounded title queries per round using LangChain's `@tool`. The active search plan fixes the location and date range. When the sample is below 12 unique jobs, the graph can widen from 60 to 120 to 365 days, expand the board set, and expose additional title variants. Each query examines up to 24 details, newest first. The HTTP client uses bounded timeouts, up to four concurrent detail reads, and reuses successful board and detail responses during the run. A failed tool choice falls back to the primary query. Provider failures are recorded in the brief, and the run can continue with partial or empty evidence. [Greenhouse Job Board API](https://docs.greenhouse.io/job-board.html)

## Evidence and limitations

- **Demand.** Counts are unique jobs observed on the configured boards. A multi-location job can appear in more than one market run. Demand, dated coverage, hiring employers, and first-published recency describe this sample. The boards can miss employers, regions, and alternative title wording.
- **Compensation.** Detectable fixed pay and ranges count toward disclosure. Usable ranges feed a midpoint median and inclusive quartiles in the requested currency. Hourly ranges are annualized at 2,080 hours. The salary recommendation requires three comparable ranges. Undetermined pay periods or currencies, conflicting ranges, and FX are handled conservatively. For plausible base-pay ranges without a stated period the parser assumes annual pay, and bare dollar amounts require a clearly mapped market. Geography and pay parsing can undercount postings with inconsistent labels.
- **Skills.** The LLM sees sequential batches of up to eight focused excerpts, including when more than 200 postings enter analysis. It returns structured entries keyed by posting ID. Terms must be present in the excerpt, known aliases merge, and each skill counts once per posting. The LLM may miss evidence outside the excerpt or surface a mentioned skill that is secondary to the role. Statistics and confidence counts are calculated in code.
- **Confidence.** High requires at least 20 supporting postings and 75% relevant coverage. Medium requires eight and 40%. Other results are Low. Coverage means dated postings for demand, comparable salary ranges for pay, or verified skill evidence for skills. These thresholds describe support within the retrieved sample.
- **Hiring outlook.** Strong recent demand across several employers can raise the outlook to Hard to fill. Otherwise Competitive is a provisional planning baseline. The sources do not report candidate supply, so the current heuristic reserves Favourable until supply evidence is available.

## Checks

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\ruff check scout tests
.\.venv\Scripts\ruff format --check scout tests
```

Automated tests use local doubles for external dependencies. Run `--check` and one live request to verify the actual integrations. See the [one-page write-up](WRITEUP.md) and [walkthrough outline](WALKTHROUGH.md).
