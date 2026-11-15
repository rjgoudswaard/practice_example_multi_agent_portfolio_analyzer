# CLAUDE.md

Instructions for Claude Code working in this repo. Human-facing overview: [README.md](README.md).

## Purpose
Practice project to learn LangGraph and LangChain by building a multi-agent portfolio analysis system. The user is learning these frameworks, so:
- **Explain as you build.** When introducing a LangGraph/LangChain concept (state, reducers, conditional edges, `create_agent`, structured output, middleware, tool schemas), say briefly what it is and why it's used here.
- Prefer small, reviewable steps over large rewrites. For bigger changes, propose a plan first.
- Keep code readable over clever; this is a learning codebase.

Additional private context (event details, rules) is in `CLAUDE.local.md` when present. It is gitignored and its content must stay out of tracked files.

## Architecture rules
- **LangGraph is the backbone**: the workflow is an explicit graph in `systems/workflow.py`. LangChain `create_agent` is used *inside* nodes when an agent needs tools.
- **Deterministic code for anything that must be correct**: statistics, risk metrics, constraint checks, rebalancing, weight normalisation. These are plain Python nodes, never LLM calls.
- **Structured output** for anything code consumes: agents return Pydantic models (e.g. weights, signals with confidence and evidence), not prose.
- **Tools** get Pydantic `args_schema`s and return errors to the model instead of raising.
- **Bounded loops**: every agent has call limits / recursion limits. Token efficiency matters; use the cheapest approach that works (plain LLM call < agent with tools).
- **No look-ahead bias**: for a given reporting date, tools and data loaders only return data up to that date. Pass the date as runtime context, don't trust the model to respect it.
- **Traceability**: each agent's reasoning and evidence is stored in state and ends up in the report. Every node is wrapped by `traced()` in `workflow.py`, which appends to the `trace` state key (a reducer), so the report can show the path the run took.
- **Check what agents claim**: deterministic checks in `utils/checks.py` compare an agent's text with its trace or the results (e.g. claimed tool failures, quoted percentages). A mismatch becomes a flag for human review in state (`analyst_flags`, `report_flags`), shown in the report's controls section. Flags never change approval; approval depends on the investment limits only.
- **Report text vs. figures**: the `report_writer` agent writes the report's prose from a briefing assembled by code; numbers, tables, charts and approval are always rendered by code. The writer degrades gracefully: on failure the report falls back to the agents' own texts.

## Code conventions
- Alias every name imported from LangChain (`langchain`, `langchain_core`, ...) as `LC_<name>` and every name from LangGraph as `LG_<name>`, one import per line, e.g. `from langgraph.graph import START as LG_START`. Applies to `systems/`, `utils/` and notebooks; not to `core/`, which stays unchanged.
- Charts are built with `matplotlib.figure.Figure`, not `pyplot`, so the same function serves the notebook (`display(fig)`) and the PDF.

## Where changes go
| Change | Location |
|---|---|
| New/changed agent (prompt, tools, output schema) | `systems/agents.py` |
| New tool | `systems/tools.py` |
| Graph wiring (nodes, edges, branches) | `systems/workflow.py`; wrap new nodes in `traced(...)` |
| New node in the diagram and report | also `DIAGRAM_LAYOUT` + `NODE_KINDS` in `utils/charts.py`, `NODE_PAGES` in `utils/report.py`, `NODE_DIAGRAMS` in `utils/make_guide_images.py` and a section in `docs/langgraph_langchain.md` (`tests/test_guide.py` checks the last two) |
| LangGraph/LangChain guide | text in `docs/langgraph_langchain.md` (edit directly); images drawn by `utils/make_guide_images.py` into `docs/img/`. Update both when a node's kind or inner steps change, then regenerate the images |
| New field passed between nodes | `systems/state.py` (undeclared keys are silently dropped) |
| Universe, constraints, dates, model choice | `config.py` (keep constraints configurable, never hardcode in prompts) |
| Checks on agents' claims | `utils/checks.py` |
| Charts, workflow diagram, cover image | `utils/charts.py` (shared by report and notebook) |
| Report layout | `utils/report.py`; `build_report(result, path)` keeps its name and signature |
| Data loading, metrics, portfolio rules | `utils/` |
| Run harness, LLM factory | `core/` — keep stable; change only when explicitly asked |

## Environment
- Windows, conda env `multi-agent-portfolio-analyzer` (Python 3.12), defined in `environment.yml` + `requirements.txt`.
- Add dependencies to `requirements.txt` with pinned versions; tell the user to run `conda env update -f environment.yml --prune`. Don't install packages into the base env.
- Secrets in `.env` (gitignored): never read, print or commit them.
- Local LLM: `get_llm()` in `core/llm.py` wraps the Claude Code CLI (`claude -p`) on the user's subscription. It emulates tool calling and structured output through `--json-schema`. Every model call counts against the subscription's usage limits, so test with `--model haiku` and one date first.
- Commands (run with the env's Python): `pytest` (no model calls), `python main.py --dates 2025-10-31 --model haiku` (one date), `python -m utils.make_practice_data` (regenerate the synthetic data in `data/`), `python -m utils.make_guide_images` (no model calls; redraws the guide's images in `docs/img/`).
- To inspect a PDF visually without model calls, build a report from a run with stub LLM nodes (see `_stub_run` in `tests/test_workflow.py`) and render it to images.
- Shell pitfalls on this machine: `conda run ... python -c` cannot take multi-line code (write a script file instead), and Windows PowerShell 5.1 `Get-Content`/`Set-Content` corrupts UTF-8 files; edit files with the editor tools.

## Repo hygiene
- Never copy external documentation files (PDFs etc.) or text extracted from them into the repo.
- `outputs/`, `.env`, large/licensed data and `CLAUDE.local.md` are gitignored.
- Branch `dev` for work; `main` is the default branch. Commit only when asked.
