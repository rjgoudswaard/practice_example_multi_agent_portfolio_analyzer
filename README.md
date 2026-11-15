# multi_agent_portfolio_analyzer

A practice project for learning **LangGraph** and **LangChain** by building a multi-agent system that analyses financial markets and proposes portfolio allocations.

The goal is a **transparent, modular decision-support system**, not a black-box trading bot. Specialised agents (analysts, portfolio manager, risk manager) each produce reasoning that can be inspected and challenged. Deterministic Python code handles anything that must be exactly right, such as statistics, investment constraints and rebalancing.

> Status: a working baseline. It runs end to end on synthetic practice data and uses asset prices only; macro, news and other data sources are still to be added.

## How it works

```
statistics ──► market analyst ──► portfolio manager ──► risk review ──► risk manager ──► report
 (Python)      (LLM agent with     (LLM, structured      (Python)  ▲        (LLM)         (PDF)
                a tool)             weights)                 │      │
                                                             ▼      │
                                                          rebalance ┘
                                                           (Python, only if a limit is breached)
```

- **LangGraph** defines the workflow: nodes, edges, shared state, branching.
- **LangChain** `create_agent` is used inside nodes where an agent needs tools to explore data.
- Agent outputs that feed into code (e.g. weights) are **Pydantic models**, never free text.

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
│   ├── report.py    # build_report(result, path): the PDF (summary, process, one page per node)
│   ├── charts.py    # charts + workflow diagram, shared by report and notebook
│   └── make_practice_data.py  # generates the synthetic data
├── systems/         # The multi-agent system itself: most work happens here
│   ├── agents.py    # Agent definitions (prompts, output schemas, node functions)
│   ├── tools.py     # Tools the agents can call
│   ├── workflow.py  # LangGraph graph: nodes and edges
│   └── state.py     # Shared state and runtime context
├── config.py        # Constraints, reporting dates, model choice, file locations
├── data/            # Synthetic practice data (generated, gitignored)
├── outputs/         # Run outputs: <session id>/ with one PDF per date + weights.csv (gitignored)
├── tests/           # Tests for the deterministic parts and the graph wiring (no model calls)
├── example.ipynb    # Interactive end-to-end example
├── main.py          # CLI: run all reporting dates
├── environment.yml  # Conda environment
└── requirements.txt # Pinned pip dependencies
```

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

No API key is needed. `core/llm.py` calls the Claude Code command line (`claude -p`) with the account you are logged in to in Claude Code, so model calls count against that subscription's usage limits. The executable is found on `PATH`, in the VS Code extension folder, or through the `CLAUDE_BIN` environment variable. The model is set with `MODEL` in `config.py` or `--model` on the command line.

### Practice data

```bash
python -m utils.make_practice_data
```

This writes `data/assets.csv` (daily index levels for 23 assets, 2018-01-02 to 2026-03-31) and `data/assets-metadata.csv` (asset class, jurisdiction, currency). The numbers are simulated random walks, not market data.

## Usage

```bash
python main.py                               # all reporting dates in config.py
python main.py --dates 2025-10-31            # chosen dates
python main.py --model haiku                 # a faster, lighter model
pytest                                       # tests, no model calls
```

Each run creates `outputs/<session id>/` with one PDF per reporting date and, once every date is approved, `weights.csv`. Timing, token usage and the SHA-256 of each output file are appended to `agents.log`.

Or open `example.ipynb` for an interactive walkthrough.

## Learning resources

- LangGraph docs: https://docs.langchain.com/oss/python/langgraph/overview
- LangChain agents: https://docs.langchain.com/oss/python/langchain/agents

## Working with Claude Code

This repo is developed with Claude Code as a coding agent. Its project instructions live in [CLAUDE.md](CLAUDE.md).
