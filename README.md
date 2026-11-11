# multi_agent_portfolio_analyzer

A practice project for learning **LangGraph** and **LangChain** by building a multi-agent system that analyses financial markets and proposes portfolio allocations.

The goal is a **transparent, modular decision-support system**, not a black-box trading bot. Specialised agents (analysts, portfolio manager, risk manager) each produce reasoning that can be inspected and challenged. Deterministic Python code handles anything that must be exactly right, such as statistics, investment constraints and rebalancing.

> Status: scaffolding. The structure below is the target; folders are added as we build them.

## How it works (target pipeline)

```
data ──► statistics ──► analysts (market / macro / news) ──► portfolio manager
          (Python)            (LLM agents, in parallel)         (LLM, structured weights)
                                                                       │
                     report ◄── risk manager ◄── constraint check ◄────┘
                     (PDF)        (LLM)          (Python, rebalance if breached)
```

- **LangGraph** defines the workflow: nodes, edges, shared state, branching.
- **LangChain** `create_agent` is used inside nodes where an agent needs tools to explore data.
- Agent outputs that feed into code (e.g. weights) are **Pydantic models**, never free text.

## Project structure

```
multi_agent_portfolio_analyzer/
├── core/            # Run harness: LLM factory, running reporting dates, saving results.
│                    # Treated as stable; agents/workflow code should not need to change it.
├── utils/           # Shared helpers: data loading, reporting (PDF), metrics.
├── systems/         # The multi-agent system itself — most work happens here.
│   ├── agents.py    # Agent definitions (prompts, tools, output schemas)
│   ├── tools.py     # Tools the agents can call
│   ├── workflow.py  # LangGraph graph: nodes and edges
│   └── state.py     # Shared state passed between nodes
├── config.py        # Universe, constraints, reporting dates, model choice
├── data/            # Local practice data (not committed if large or licensed)
├── outputs/         # Run outputs: one report per date + weights.csv (gitignored)
├── notebooks/       # Exploration and an end-to-end example notebook
├── tests/           # Constraint and output validation tests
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

API keys go in a local `.env` file (gitignored), never in code.

## Usage

```bash
python main.py            # run all reporting dates
```

Or open `notebooks/example.ipynb` for an interactive walkthrough.

## Learning resources

- LangGraph docs: https://docs.langchain.com/oss/python/langgraph/overview
- LangChain agents: https://docs.langchain.com/oss/python/langchain/agents

## Working with Claude Code

This repo is developed with Claude Code as a coding agent. Its project instructions live in [CLAUDE.md](CLAUDE.md).
