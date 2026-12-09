| | gpu003 | gpu004 plan 1 |
|---|---|---|
| Hardware | 4x L40S 48 GB | same |
| Model | gpt-oss:120b, #medium, 131k ctx | same |
| Temperature | 1 | 0 |
| Driver / Ollama | 550 / newer build | 590 / 0.40.4 |
| Servers | 1 over 4 GPUs | 2, one per GPU pair |
| Concurrency | 1 | 8 (4 per server) |
| opencode | 2.3.2, shared service | 2.3.2, standalone |
| Plugin, permissions | edit only, date pinned | same |
| Prompt | original | + JSON rule, no 'Stop once' |
| Problems | test, 4,962 stdin | train, 4,436 (1,736 stdin + 2,700 call-based) |
| Wall time | 51.3 h | 8.3 h |
| Resolved | 69.9% | 61.1% |
