# multi_agent_portfolio_analyzer

A practice project for learning **LangGraph** and **LangChain** by building a multi-agent system that analyses financial markets and proposes portfolio allocations.

The goal is a **transparent, modular decision-support system**, not a black-box trading bot. Specialised agents (market analyst, portfolio manager, risk manager, report writer) each produce reasoning that can be inspected and challenged. Deterministic Python code handles anything that must be exactly right: statistics, investment constraints, rebalancing, and checking what the agents claim.

> Status: working end to end on synthetic practice data, using asset prices only. Macro, news and other data sources are still to be added.

## How it works

```
statistics ─► analyst ─► portfolio_manager ─► risk_review ─┬─► risk_manager ─► report_writer ─► PDF report
 (Python)     (LLM agent    (LLM, structured     (Python)  ▲ │     (LLM)        (LLM, structured
              + tool)        weights)                      │ ▼                    report text)
                                                         rebalance
                                                         (Python, only if a limit is breached)
```

| Node | Type | What it does |
|---|---|---|
| `statistics` | Python | Return, volatility and Sharpe-like score per asset, from prices up to the reporting date only |
| `analyst` | LLM agent with a tool | High / neutral / low signal per asset with a rationale; may call `get_asset_statistics` for a shorter window |
| `portfolio_manager` | LLM, structured output | Proposes long-only weights plus a rationale |
| `risk_review` | Python | Checks the weights against every limit in `config.py` |
| `rebalance` | Python | Scales over-limit groups down to their cap; runs only if `risk_review` finds a breach |
| `risk_manager` | LLM | Explains the final portfolio and the remaining risk |
| `report_writer` | LLM, structured output | Writes the report's prose from the other agents' outputs; takes no decisions and changes no figures |

Concepts used:
- **LangGraph** defines the workflow: nodes, edges, shared state, a conditional edge (router) for the rebalance loop, retry policies.
- A **reducer** on the `trace` state key: every node appends an entry (node, seconds, keys written, breaches/flags), so the final state records the path the run took.
- **LangChain** `create_agent` with middleware (call limits) runs the analyst's tool loop inside its node.
- Anything code consumes (signals, weights, report text) is a **Pydantic model**, never free text.
- **Runtime context** carries the reporting date, so tools can never read data after it (no look-ahead).

### Governance: checks on what the agents claim

The language models never have the final say. Besides the limit checks, plain Python compares what the agents *write* with what actually happened (`utils/checks.py`):
- **Analyst:** did it call its tool; does it claim a tool failure that did not happen; does it cite a data window that was never computed; is there exactly one signal per asset?
- **Report writer:** is every percentage it quotes a rounding of a figure in the results; is there a commentary for every section?

A mismatch becomes a **flag for human review**. It does not block the portfolio: approval depends on the investment limits only. The report writer is also allowed to fail: it retries once, and if it still fails the report falls back to the agents' own texts, with a flag.

### The report

One PDF per reporting date (`utils/report.py`):

- **Cover:** generated from the data (price history of all assets up to the reporting date).
- **Contents:** with page numbers and PDF bookmarks.
- **Executive summary:** key-figure tiles (status, exposure per limit, number of review flags), points for attention (written by code), then headline, key messages with section references, positioning, main risks and review points (written by the report writer).
- **1 How this report was made:** the workflow graph and the path this run took, with timings and tokens.
- **2–7 One section per node:** each starts with a small diagram showing where in the graph the reader is, then the report writer's commentary (in a box with a blue bar), then the node's own output: charts, tables and the agent's own text.
- **8 Controls and checks:** approval against the limits, and the consistency checks on the analyst and the report writer.

## Project structure

```
multi_agent_portfolio_analyzer/
├── core/            # Run harness, treated as stable
│   ├── llm.py       # get_llm(): the chat model (locally: Claude Code on your Claude subscription)
│   ├── session.py   # start_session(): one output folder per run
│   ├── run.py       # run_date(): run one reporting date, log time and tokens
│   └── results.py   # save the PDF per date, write_weights(): weights.csv
├── utils/           # Shared helpers
│   ├── data.py      # read_assets(as_of=...): never returns data after the date
│   ├── metrics.py   # return, volatility, Sharpe-like score
│   ├── portfolio.py # normalise weights, check constraints, rebalance
│   ├── checks.py    # deterministic checks on the analyst's and report writer's claims
│   ├── charts.py    # charts, workflow diagram and cover image, shared by report and notebook
│   ├── report.py    # build_report(result, path): the PDF
│   ├── make_practice_data.py  # generates the synthetic data
│   └── make_guide_images.py   # draws the images of the guide in docs/
├── systems/         # The multi-agent system itself: most work happens here
│   ├── agents.py    # Agent definitions (prompts, output schemas, node functions)
│   ├── tools.py     # Tools the agents can call
│   ├── workflow.py  # LangGraph graph: nodes, edges, the trace wrapper
│   └── state.py     # Shared state (incl. the trace reducer) and runtime context
├── docs/            # langgraph_langchain.md: guide to this repo's design, images in docs/img/
├── config.py        # Constraints, reporting dates, model choice, file locations
├── data/            # Synthetic practice data (generated, gitignored)
├── outputs/         # Run outputs: <session id>/ with one PDF per date + weights.csv (gitignored)
├── tests/           # Deterministic parts, graph wiring, checks and report build (no model calls)
├── example.ipynb    # Interactive walkthrough: one run, then one section per node
├── main.py          # CLI: run all reporting dates
├── environment.yml  # Conda environment
└── requirements.txt # Pinned pip dependencies
```

### Code conventions

- Every name imported from LangChain is aliased `LC_<name>` and every name from LangGraph `LG_<name>` (one import per line), e.g. `from langgraph.graph import StateGraph as LG_StateGraph`. Search for `LC_` or `LG_` to see where each framework is used. `core/` is the exception, because it stays unchanged.
- When you add a node to the graph, also add it to `DIAGRAM_LAYOUT` and `NODE_KINDS` in `utils/charts.py` (diagram position and label), to `NODE_PAGES` in `utils/report.py` (its report section), to `NODE_DIAGRAMS` in `utils/make_guide_images.py` and as a section in `docs/langgraph_langchain.md` (its place in the guide; `tests/test_guide.py` checks this).

## Setup

Requires [Anaconda/Miniconda](https://docs.conda.io/). Python 3.12.

```bash
conda env create -f environment.yml
conda activate multi-agent-portfolio-analyzer
```

After changing `requirements.txt`:

```bash
conda env update -f environment.yml --prune
```

### Model access

No API key is needed. `core/llm.py` calls the Claude Code command line (`claude -p`) with the account you are logged in to in Claude Code, so model calls count against that subscription's usage limits. The executable is found on `PATH`, in the VS Code extension folder, or through the `CLAUDE_BIN` environment variable.

The model is set with `MODEL` in `config.py` (default `claude-opus-5-5`) or `--model` on the command line. A run makes 4–8 model calls per reporting date (the analyst up to 5, the other agents 1 each). Use `--model haiku` for quick tests: it is faster and lighter on usage limits, but it often skips the analyst's tool call (the consistency checks flag this).

### Practice data

```bash
python -m utils.make_practice_data
```

This writes `data/assets.csv` (daily index levels for 23 assets, 2018-01-02 to 2026-03-31) and `data/assets-metadata.csv` (asset class, jurisdiction, currency). The numbers are simulated random walks, not market data.

## Usage

```bash
python main.py                               # all reporting dates in config.py
python main.py --dates 2025-10-31            # chosen dates
python main.py --dates 2025-10-31 --model haiku   # quick test on a lighter model
pytest                                       # tests, no model calls
python -m utils.make_guide_images            # redraw the guide's images, no model calls
```

Each run creates `outputs/<session id>/` with one PDF per reporting date and, once every date is approved, `weights.csv`. Timing, token usage and the SHA-256 of each output file are appended to `agents.log`.

`example.ipynb` runs the graph once for one date with `workflow.stream(...)`, recording each node's output, then has one section per node with the same charts as the report. Re-running a chart cell costs no model calls. A last cell shows how to re-run a single node directly, e.g. to try a changed prompt.

## Learning resources

**Guide to this repo:** [docs/langgraph_langchain.md](docs/langgraph_langchain.md) explains which parts are LangGraph and which are LangChain, how the workflow graph is built, who decides inside a node (code only, single model call, prebuilt `create_agent` loop, or a custom subgraph combining them) with a diagram per node, and the patterns for choosing the next node (code router, supervisor, parallel analysts, debate, human in the loop). The images are drawn from the code by `python -m utils.make_guide_images`; run it again after changing the workflow.

- LangGraph docs: https://docs.langchain.com/oss/python/langgraph/overview
- LangChain agents: https://docs.langchain.com/oss/python/langchain/agents

## Working with Claude Code

This repo is developed with Claude Code as a coding agent. Its project instructions live in [CLAUDE.md](CLAUDE.md).
