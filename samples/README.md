# Live sample runs

These briefs were generated through the CLI using the public Greenhouse Job Board API and the configured Ollama model. Each JSON includes the request, clarification history, per-query routing, and posting IDs and links. Posting descriptions were used during analysis and are not included in these files. Sourcing results will change as employers publish or close listings.

| Run | Original input | Clarification | Output |
| --- | --- | --- | --- |
| Clear | `Data Scientist, New York` | None. | [JSON](clear/brief.json) · [Markdown](clear/brief.md) |
| Ambiguous | `Engineer, United States` | Specific role and market. Answers were `Software Engineer` and `New York`. | [JSON](ambiguous/brief.json) · [Markdown](ambiguous/brief.md) |

New York cases exercise the default employer boards with the sample configuration. They use the clear and ambiguous request shapes described in the assessment.

```powershell
.\.venv\Scripts\python -m scout 'Data Scientist, New York' --output .scout-run/clear
.\.venv\Scripts\python -m scout 'Engineer, United States' --output .scout-run/ambiguous
```
