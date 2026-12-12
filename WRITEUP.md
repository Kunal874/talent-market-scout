# Talent Market Scout · One-page write-up

## Architecture

Talent Market Scout turns a role and location into a short brief grounded in publicly available Greenhouse listings. I used a typed LangGraph `StateGraph` so both routing decisions are visible. The intake node decides whether to clarify. The fetch node decides whether the sample is large enough or needs one of two broader searches. The state keeps the original and resolved request, plan, query history, postings, analysis, and brief, which makes it possible to explain why a number appeared or why a search ran again.

A LangChain tool exposes the jobs API. The local Ollama model chooses among allowed title searches. The graph fixes geography, target, and windows. The same model extracts skills in bounded batches and returns Pydantic data. Code deduplicates postings, checks mentions against the source excerpts, and computes counts and compensation. A Pydantic brief carries the resulting evidence into Markdown and JSON.

## Human-in-the-loop

A vague role or broad market pauses at `interrupt()`. The CLI presents targeted questions and resumes with `Command(resume=answers)` and the same thread ID. The `InMemorySaver` checkpoint preserves the pending state in the current process. Answers become part of the brief. If an answer leaves the role or market unresolved, the graph records the limitation and finishes without fetching from an assumed market.

## Failure modes

The selected employer boards favor tech roles and the API exposes open listings, so the counts describe observed competition. Posting text can omit dates, pay, or required skills. The salary calculation excludes ambiguous ranges and other currencies, and hourly conversion assumes a 2,080-hour year. The model can miss skills beyond its excerpt or return invalid entries. Retry and fallback messages appear in the brief. Outlook is directional because listings expose demand without telling us how many candidates are available.

## What’s next

I would add a second public posting source, validate company and location normalization against labeled examples, and measure extraction quality on a small hand-audited skill set. I would also evaluate a persistent checkpointer if runs need to survive application restarts. A reliable supply signal would let the outlook distinguish a strong candidate pool from a market with sparse posting evidence.
