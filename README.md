# Euglena (webRAG)

**Make a cheap model's web-research answer auditable: every claim pinned to a verbatim span on a fetched page, every number derived by unit-checked code, every verdict (ANSWER / PARTIAL / ABSTAIN) computed rather than guessed, and every run replayable at $0.**

![Euglena: an auditable evidence ledger for cheap-model web research](docs/media/hero.jpg)

| Measured | value | how |
|---|---|---|
| Certified answers that were wrong | **6.7%** vs 63.5% base | mint02: 192 cells, 4 local models, frozen-corpus replay; only 10.4% of cells certify |
| Compiled plan, gpt-5-mini vs gemini-3.1-pro | **0.896** at $0.017/task vs 0.896 at $0.169 | 1,026 live runs, 38 tasks (closed-out 2026-07) |
| Offline tests | **9,921** collected | `pytest --collect-only agent/tests`, no keys, no network |

Honest state: no mean-score win is claimed. Against an off-the-shelf LangGraph agent the evidence loop scores
0.100 lower at about 3x the wall clock, and coverage is low because most cells mint zero derivations (120 of 144 cells). Every claim
and every retraction: [STATE_OF_EVIDENCE](docs/STATE_OF_EVIDENCE_2026-09-07.md). The hosted product
(<https://euglena.vercel.app/>) is in low-maintenance mode; research continues on the Ledger.

```bash
git clone https://github.com/Muxite/webRAG && cd webRAG/services && cp keys.env.example keys.env
docker compose --profile test run --rm agent-test     # the offline suite, $0
docker compose up -d                                  # gateway :8080, UI :5173
```

![Euglena Ledger: the model gathers, code derives, checks and decides](docs/media/diagram.svg)

Entry point `agent/app/ledger_api.py` (`run(question, sources)` returns a `LedgerResult`), CLI
`scripts/ledger_run.py`. The repo also holds the Graph-of-Thoughts engine the Ledger grew out of (expand, evaluate, merge,
finalize over search, visit, think and save leaves, with ChromaDB memory, dedup and a dynamic beam); inside the
Ledger it now works as a dependency analyzer.

| Backend | `SEARCH_PROVIDER` / `PAGE_READER` | Cost |
|---|---|---|
| Google results, paid | `serper` (default), `brave` | paid key |
| Research shim, keyless | `research` (search 28/30 hits vs 1/30 bare SearXNG; reads 27/36 vs 14/36 plain fetch) | $0 |
| Self-hosted / offline | `searxng`, `corpus` (frozen replay) | $0 |
| Page fetch fallback | `browser` (default, headless Chromium), `research`, `research+browser` | local CPU / $0 |

Unknown values fail closed, so a typo never falls through to a paid backend.

Everything the old front page carried (versions, the Compiled v1 benchmark and charts, DAG v2 notes, features,
observability, deploy paths, live benchmarks, env vars, layout, doc map, timeline):
[ARCHITECTURE.md](ARCHITECTURE.md). System design and message flow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Ledger design and KPIs: [docs/LEDGER.md](docs/LEDGER.md).
