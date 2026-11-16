# LangGraph and LangChain in this repository

How the multi-agent portfolio workflow is built, and which framework does what.

> The images in this guide are drawn from the code by `python -m utils.make_guide_images` (no model calls).
> Run it again after changing the workflow. `tests/test_guide.py` checks that every node in the graph has a
> section and a diagram here.

**Contents**
1. [Two frameworks, three packages](#1-two-frameworks-three-packages)
2. [The workflow: designed in LangGraph](#2-the-workflow-designed-in-langgraph)
3. [Inside a node: who decides what happens next?](#3-inside-a-node-who-decides-what-happens-next)
4. [Node by node](#4-node-by-node)
5. [Between nodes: who picks the next node?](#5-between-nodes-who-picks-the-next-node)
6. [Example: a custom subgraph node](#6-example-a-custom-subgraph-node)

---

## 1. Two frameworks, three packages

In one sentence: **LangGraph decides what runs and in what order; LangChain does the model work inside a step.**
Both build on `langchain_core`, the shared foundation.

| Package | What it is for | Where in this repo |
|---|---|---|
| `langgraph` | The workflow engine: shared typed state, nodes, edges, conditional routing, loops, retry policies, run context, recursion limit. | [systems/workflow.py](../systems/workflow.py) (the graph), [systems/state.py](../systems/state.py) (state and context), `Runtime` in every node |
| `langchain` | Ready-made agent pieces: `create_agent` (the tool loop), tools, middleware such as call limits, structured-output strategies. | [systems/agents.py](../systems/agents.py) (`create_agent`, middleware, `ToolStrategy`), [systems/tools.py](../systems/tools.py) (`@tool`, `ToolRuntime`) |
| `langchain_core` | Shared building blocks: message types, the chat-model interface (`invoke`, `with_structured_output`, `bind_tools`), Runnables, callbacks. | Messages in `systems/agents.py`, the custom chat model in [core/llm.py](../core/llm.py), token counting in [core/run.py](../core/run.py) |

**Rule of thumb**
- If you could draw it as boxes and arrows (order, branches, loops), it is LangGraph.
- If it is "talk to a model, maybe let it call tools", it is LangChain.
- You could swap LangChain out of a node (for example for a raw API call) and the graph would not notice.
  You could not remove LangGraph without rewriting the orchestration.

**Where they meet**
- `create_agent` is a LangChain function, but what it returns is a **compiled LangGraph graph**. The analyst
  node therefore runs a small graph inside a node of the big graph. So "LangChain agent" versus "LangGraph
  graph" is not an either/or: the real question is whether you use a prebuilt graph or design your own.
- The **run context** travels through both: the outer graph passes `runtime.context` into
  `agent.invoke(..., context=...)`, and the agent hands it to the tool as `ToolRuntime.context`. One `RunContext`
  object goes graph → agent → tool, which is how the reporting date is enforced without trusting the model.

---

## 2. The workflow: designed in LangGraph

The whole investment process is one explicit graph, built by hand in `build_workflow()` in
[systems/workflow.py](../systems/workflow.py). Order matters for governance (the risk review must always run),
several steps are plain code, and every run should follow a predictable path. That is why the workflow is not
left to an orchestrating model (see [section 5](#5-between-nodes-who-picks-the-next-node) for the alternatives).

![The workflow graph](img/workflow.png)

The same figure heads the PDF reports. Solid arrows are fixed edges; the dashed arrows leave `risk_review`
through a conditional edge, where a Python router chooses the next node.

### LangGraph concepts used

| Concept | What it does | In this repo |
|---|---|---|
| State | One dictionary all nodes share. A node returns only the keys it changed; undeclared keys are silently dropped. | `PortfolioState` (TypedDict) in `systems/state.py` |
| Reducer | Says how a returned value is merged. Default: replace. `operator.add`: append. | `trace: Annotated[list, operator.add]` records the path of every run |
| Node | A function `(state, runtime) -> dict of changed keys`. | seven nodes, added with `add_node` |
| Edge | Fixed order between nodes. | `add_edge(START, "statistics")`, ... |
| Conditional edge | A router function reads the state and returns the next node's name. | `after_risk_review`: `rebalance` or `risk_manager` (plain Python, not a model) |
| Loop | An edge back to an earlier node. | `rebalance → risk_review`, bounded by `MAX_REBALANCES` in `config.py` |
| Retry policy | Re-runs a node that raised an error. | `RetryPolicy(max_attempts=2)` on the LLM nodes |
| Run context | Fixed parameters for one run, readable by nodes and tools, not changeable by them. | `RunContext`: reporting date, model, lookback, constraints |
| Compile / invoke | `compile()` checks the graph; `invoke()` runs it. The recursion limit caps the number of steps. | `core/run.py`: `invoke(..., context=..., config={"recursion_limit": ...})` |

### The shape of `build_workflow()`

Simplified (the real function also wraps every node in `traced(...)`, which appends an entry to the `trace`):

```python
graph = StateGraph(PortfolioState, context_schema=RunContext)

graph.add_node("statistics", statistics_node)
graph.add_node("analyst", analyst_node, retry_policy=llm_retry)
graph.add_node("portfolio_manager", portfolio_manager_node, retry_policy=llm_retry)
graph.add_node("risk_review", risk_review_node)
graph.add_node("rebalance", rebalance_node)
graph.add_node("risk_manager", risk_manager_node, retry_policy=llm_retry)
graph.add_node("report_writer", report_writer_node)

graph.add_edge(START, "statistics")
graph.add_edge("statistics", "analyst")
graph.add_edge("analyst", "portfolio_manager")
graph.add_edge("portfolio_manager", "risk_review")
graph.add_conditional_edges("risk_review", after_risk_review, ["rebalance", "risk_manager"])
graph.add_edge("rebalance", "risk_review")          # the loop
graph.add_edge("risk_manager", "report_writer")
graph.add_edge("report_writer", END)

workflow = graph.compile()
```

---

## 3. Inside a node: who decides what happens next?

To the graph, every node is just a function that reads the state and returns changes. What happens inside is up
to us. The useful question is: **inside the node, who decides what happens next: our code or the model?** That
gives three behaviours, from no model at all to a model that chooses its own steps:

| Behaviour | Who decides the steps | The model decides |
|---|---|---|
| Code only | code | nothing (there is no model) |
| Single model call | code | only the content of its one answer |
| Prebuilt agent loop | the model, within limits | which tools, which arguments, how many rounds, when to answer |

A fourth option is not a fourth behaviour but **a way of combining them**: a custom subgraph, where we design
the inner steps ourselves and use code steps, single calls and tool loops as building blocks.

In every diagram, the strip on top shows the behaviour (left of the line) or the combination (right of it); the
boxes below show the steps inside the node.

**Every model step is surrounded by code.** No node is "just a model": code builds the prompt from the state
beforehand, and code validates, cleans or checks the answer afterwards. A node is named after its most
autonomous step, but the code around it is what makes the result safe to pass on.

### Code only (no model)

![Code-only node](img/kind_python.png)

A plain function that reads the state and returns the keys it changed. Use it for anything that must be correct:
statistics, risk metrics, constraint checks, rebalancing. Zero tokens, same output every time.

No model runs *in* these nodes, but model output can flow *into* them as data: `risk_review` checks the weights
the portfolio manager proposed, and `utils/checks.py` compares what agents wrote with what they did. That is the
point: code gets the last word on anything a model produced.

### Single model call

![Single-call node](img/kind_llm_call.png)

Code builds a prompt from the state, the model is called once, and the answer is either text (for people) or a
Pydantic object (for code, via `with_structured_output`). Use it when every input is already known. The model has
no freedom to fetch anything; code picks what it sees.

### Prebuilt agent loop (`create_agent`)

![Prebuilt agent loop node](img/kind_agent.png)

LangChain's `create_agent` builds a small LangGraph graph for us: model → tools → model, until the model gives
its final answer. With `ToolStrategy`, that final answer is itself a tool call (the model "calls" the answer
schema), so the loop ends when the model submits an answer that passes validation; an invalid answer goes back
to the model as an error and costs another round. The model decides which tools, which arguments, how many rounds
and when to answer. It is bounded by middleware (call limits), the tools' schemas and the run context. Use it when
the model must choose what to look up.

Why a loop at all: a model cannot run a tool itself. It can only ask for a call; code runs it and calls the model
again with the result. So any tool use takes at least two model calls, and the number of rounds depends on what
the model finds.

### Custom subgraph: combining the behaviours

![Custom subgraph node](img/kind_subgraph.png)

We write the node's inner graph ourselves with `StateGraph`, using the three behaviours as building blocks: fixed
code steps, code checks between model calls, branches, different models per step, human approval. It could even
contain a `create_agent` as one step. More code, but full control, and every inner step can appear in the trace.
Use it when the inner steps matter for governance, cost or reliability.

Note that the prebuilt loop *is* a small LangGraph graph; we could build exactly the same loop by hand. So the
difference between the last two options is not "LangChain versus LangGraph" but **who designed the inner control
flow**: a ready-made one, or our own.

### Comparison

| Option | Model's freedom | Our control | Cost | Used for |
|---|---|---|---|---|
| Code only | none (no model) | full | zero tokens | `statistics`, `risk_review`, `rebalance` |
| Single model call | only the answer's content | full: code picks the inputs | lowest | `portfolio_manager`, `risk_manager`, `report_writer` |
| Prebuilt agent loop | which tools, arguments, rounds, when to answer | tools, schemas, middleware limits, run context | medium | `analyst` |
| Custom subgraph | wherever we allow it | step by step | depends on the design | not yet (e.g. a future news analyst, [section 6](#6-example-a-custom-subgraph-node)) |

**Which option to pick**
- Must it be correct (maths, limits)? → code only.
- Does the model only turn given inputs into an output? → single call, with structured output if code uses it.
- Must the model choose what to look up? → prebuilt agent loop with call limits.
- Do the inner steps need fixed steps, checks or branches? → custom subgraph.
- Before building a custom subgraph, check whether middleware (human approval, limits, summarisation) is enough.

---

## 4. Node by node

One section per node in the compiled graph, in graph order.

| Node | Behaviour | Code around the model | LangGraph | LangChain |
|---|---|---|---|---|
| `statistics` | code only | – | node | – |
| `analyst` | prebuilt agent loop | prompt; consistency check | node + retry | `create_agent` + tool + middleware |
| `portfolio_manager` | single model call | prompt; weight clean-up | node + retry | one call, structured output |
| `risk_review` | code only | – | node + conditional edge after it | – |
| `rebalance` | code only | – | node + edge back to `risk_review` | – |
| `risk_manager` | single model call | prompt from computed figures | node + retry | one call, plain text |
| `report_writer` | single model call | briefing; percentage check | node (retries itself) | one call, structured output |

### `statistics`: code only

![statistics node](img/node_statistics.png)

- **What it does:** reads asset prices up to the reporting date and computes, per asset, the annualised mean
  return, volatility and a Sharpe-like score.
- **Why this option:** these numbers must be correct and reproducible, and no judgement is involved. A model
  would only add cost and the risk of wrong arithmetic. Zero tokens.
- **LangGraph:** a plain function node: `(state, runtime) -> {"asset_stats": ...}`. The reporting date comes from
  `runtime.context`, never from a model, which is how look-ahead is prevented.
- **LangChain:** none.
- **Code:** `statistics_node` in `systems/workflow.py`; maths in `utils/metrics.py`.

### `analyst`: prebuilt agent loop

![analyst node](img/node_analyst.png)

- **What it does:** rates every asset high / neutral / low with a one-sentence rationale, plus a short summary. It
  may call `get_asset_statistics` (e.g. with a shorter window) before answering.
- **Why this option:** it is the one role where the model should choose what to look at, so it gets a tool loop.
  Honest note: today the prompt tells it to make one fixed tool call, so a single call with both windows fetched
  by code would do the same job. The loop pays off once macro, news and Polymarket tools are added and the next
  lookup depends on the last result.
- **How the loop ends:** `ToolStrategy(AnalystReport)` offers the answer schema to the model as one more tool.
  The loop ends when the model calls it with a valid `AnalystReport`; a schema error goes back to the model and
  costs another round. Middleware stops the loop after 5 model calls or 2 statistics calls; if no valid report
  came out, the node raises and its retry policy runs it once more.
- **LangGraph:** a node in the outer graph with `RetryPolicy(max_attempts=2)`. Inside, `create_agent` returns a
  compiled LangGraph graph (model ⇄ tools), built on every run. The agent's message history stays private to
  this node; only the results and a record of the tool calls go into the state.
- **LangChain:** `create_agent`; `@tool` with a Pydantic `args_schema` and `ToolRuntime` (the tool reads the date
  from the run context); `ModelCallLimitMiddleware` and `ToolCallLimitMiddleware` (bounded loop);
  `ToolStrategy(AnalystReport)` for the structured final answer.
- **Code around the model:** the prompt with the statistics table before; `check_analyst` after, which compares
  the summary with the tool calls actually made and flags contradictions for human review.
- **Code:** `build_analyst` and `analyst_node` in `systems/agents.py`; the tool in `systems/tools.py`;
  `check_analyst` in `utils/checks.py`.

### `portfolio_manager`: single model call, structured output

![portfolio_manager node](img/node_portfolio_manager.png)

- **What it does:** proposes portfolio weights with a rationale.
- **Why this option:** everything it needs is already in the state, so there is nothing to look up. A tool loop
  would only add calls and ways to go wrong. Respecting the limits is not its job: `risk_review` and `rebalance`
  enforce them in code.
- **LangGraph:** a node with `RetryPolicy(max_attempts=2)`: if the model returns output that fails the schema,
  the node runs again once.
- **LangChain:** `get_llm(...).with_structured_output(Allocation)` plus `SystemMessage` / `HumanMessage`.
- **Code around the model:** the prompt (with the constraints from `config.py`) before; `normalise_weights` after,
  which drops unknown assets, sets negatives to zero and scales the total to 100%.
- **Code:** `portfolio_manager_node` in `systems/agents.py`; `normalise_weights` in `utils/portfolio.py`.

### `risk_review`: code only

![risk_review node](img/node_risk_review.png)

- **What it does:** checks the current weights against every constraint in `config.py` (long-only and the group
  caps). It changes no weights.
- **Why this option:** limits must hold on every date. The model never has the final say on them.
- **LangGraph:** a plain node, followed by a conditional edge. The router `after_risk_review` is also plain
  Python: rebalance while there are breaches and rebalances left, otherwise go on to the risk manager. That loop
  lives in the outer graph, not inside this node.
- **LangChain:** none.
- **Code:** `risk_review_node` and `after_risk_review` in `systems/workflow.py`; checks in `utils/portfolio.py`.

### `rebalance`: code only

![rebalance node](img/node_rebalance.png)

- **What it does:** scales each over-limit group down to its cap and moves the freed weight to assets outside
  every capped group; then the graph goes back to `risk_review`.
- **Why this option:** a fixed, explainable rule: the same input always gives the same output, and every change
  is written to `risk_adjustments` for the report.
- **LangGraph:** a plain node with an edge back to `risk_review`: this is the loop in the workflow diagram. It is
  bounded by `MAX_REBALANCES` in `config.py` (checked by the router) and by the graph's recursion limit.
- **LangChain:** none.
- **Code:** `rebalance_node` in `systems/workflow.py`; `rebalance` in `utils/portfolio.py`.

### `risk_manager`: single model call, plain text

![risk_manager node](img/node_risk_manager.png)

- **What it does:** explains the final portfolio to the investment committee in at most 150 words.
- **Why this option:** it explains numbers that code has already computed. It should not fetch anything, or it
  could explain numbers other than the ones actually used. No code consumes its text, so no schema is needed:
  the cheapest kind of model call.
- **LangGraph:** a node with `RetryPolicy(max_attempts=2)`.
- **LangChain:** `get_llm(...).invoke([...])` with `SystemMessage` / `HumanMessage`; returns an `AIMessage` whose
  content is the text.
- **Code around the model:** the prompt holds only figures computed by code (weights, exposures, adjustments,
  breaches). Its text is not checked automatically; it is shown in the report as the agent's own words.
- **Code:** `risk_manager_node` in `systems/agents.py`.

### `report_writer`: single model call, structured output

![report_writer node](img/node_report_writer.png)

- **What it does:** writes the report's prose: headline, key messages, positioning, risks, watch points and a
  commentary per section.
- **Why this option:** code assembles a briefing with everything it may use, so no lookups are needed. It takes
  no decisions and changes no figures.
- **LangGraph:** a node without a retry policy: it retries itself in Python and, if both attempts fail, returns an
  empty draft plus a flag, so the date still completes (the weights do not depend on it).
- **LangChain:** `get_llm(...).with_structured_output(ReportDraft)`.
- **Code around the model:** `_writer_briefing` formats every figure beforehand; `check_report` afterwards checks
  that every percentage it quotes matches the results and that every section has a commentary.
- **Code:** `report_writer_node` in `systems/agents.py`; `check_report` in `utils/checks.py`.

---

## 5. Between nodes: who picks the next node?

Section 3 asked who decides *inside* a node. For a multi-agent system the same question matters one level up:
**who decides which node runs next?** In LangGraph that is set by the edges: a fixed edge (`add_edge`), a
conditional edge whose router is code or a model (`add_conditional_edges`), several edges at once (parallel),
or a pause for a human (`interrupt`).

In this repo every step is chosen by code: fixed edges plus one Python router. Below are the common patterns,
what they need in LangGraph, and what they cost.

### Code router (used here)

![Code router](img/pattern_code_router.png)

A conditional edge whose router is a plain Python function that reads the state. In this repo,
`after_risk_review` sends the run to `rebalance` on a breach and to `risk_manager` otherwise.

- **LangGraph:** `add_conditional_edges("risk_review", after_risk_review, ["rebalance", "risk_manager"])`.
- **When it fits:** the rule for the next step can be written down (a limit breached, a flag set, a counter).
- **Cost and governance:** zero tokens; the same state always takes the same path, so runs are comparable
  across dates and easy to explain.

### Supervisor (model router)

![Supervisor](img/pattern_supervisor.png)

A model decides which agent runs next, sees the result, and decides again until it says it is done. This is the
"AI coordinator" design.

- **LangGraph:** a supervisor node that returns its choice as structured output (a `Literal` of agent names), and a
  conditional edge that routes on it; workers have an edge back to the supervisor. Alternatively the node returns
  `Command(goto=...)`.
- **When it fits:** the order of work really depends on what earlier agents found, and there are many
  specialists to choose from.
- **Cost and governance:** an extra model call per step, and paths that differ from run to run. Keep it bounded:
  a step counter in the state, a recursion limit, and steps that must always run (such as the risk review)
  placed after the supervisor with fixed edges, never left to its choice.

### Parallel analysts (fan-out, fan-in)

![Parallel analysts](img/pattern_parallel.png)

Several independent agents run side by side on the same input, and a code step merges their outputs before the
next agent uses them.

- **LangGraph:** several edges out of one node run their targets in the same step; edges from all of them into a
  merge node wait for all. Each analyst writes its own state key, or a list key with a reducer
  (`Annotated[list, operator.add]`) so their outputs are combined instead of overwritten. `Send` does the same
  for a number of branches only known at run time.
- **When it fits:** the specialists do not depend on each other (macro, news and market views of the same date).
- **Cost and governance:** the same tokens as running them one after another, but faster. The merge step is a
  good place for a code check on conflicting views.

### Debate (propose, challenge, decide)

![Debate](img/pattern_debate.png)

One agent proposes, a second agent challenges, and a judge decides to accept or send it back for revision.

- **LangGraph:** a loop like the rebalance loop: a conditional edge after the judge, with a round counter in the
  state as the bound. The judge can be code (accept when no objection is above a severity) or a model.
- **When it fits:** decisions that should survive a challenge, which also makes the reasoning inspectable: the
  objections and the answers end up in the state and the report.
- **Cost and governance:** two or more model calls per round. A code judge keeps the final decision
  deterministic; a model judge adds judgement but another source of error.

### Human in the loop

![Human in the loop](img/pattern_human.png)

The graph pauses at a decision point and waits for a person, who approves, edits or rejects; then the run
continues from where it stopped.

- **LangGraph:** `interrupt(...)` inside a node pauses the run and saves the state; it needs a checkpointer
  (`graph.compile(checkpointer=...)`). The run is resumed with `Command(resume=...)` carrying the human's
  decision. A code router can make the pause conditional, e.g. only when there are flags or a breach.
- **When it fits:** decisions with real consequences, or whenever the automatic checks raised a flag.
- **Cost and governance:** no tokens, but the run is no longer fully automatic. It is the clearest form of human
  oversight: the person's decision is recorded in the state like any agent's output.

### Summary

| Pattern | Who picks the next node | Tokens | Same path every run? |
|---|---|---|---|
| Fixed edges | nobody: always the same | none | yes |
| Code router (used here) | Python function | none | yes, for the same state |
| Supervisor | a model | one call per step | no |
| Parallel analysts | nobody: all branches run | as sequential | yes |
| Debate | code or model judge | per round | yes with a code judge |
| Human in the loop | a person | none | depends on the person |

These patterns combine: for example, parallel analysts feeding a portfolio manager, a debate between the
portfolio manager and a critic, the code-enforced risk review, and a human pause only when a check raises a flag.

---

## 6. Example: a custom subgraph node

None of today's nodes needs this, but it is the natural next step for a data-gathering analyst. Compared with the
prebuilt loop, the fixed first step, the code check between model calls and the choice of a different model for
writing are things we decide, not the model.

![Example: news analyst as a custom subgraph](img/example_news_analyst.png)

Sketch of the code (not part of the repo, not tested). `ToolNode` and `tools_condition` are LangGraph's prebuilt
pieces for running tool calls and routing on them.

```python
class NewsState(MessagesState):          # the subgraph's own state (messages + extra keys)
    headlines: list[dict]
    searches: int

g = StateGraph(NewsState, context_schema=RunContext)
g.add_node("fetch_headlines", fetch_headlines)    # Python: always runs first, date from runtime.context
g.add_node("choose", choose_searches)             # model with search_news bound as a tool
g.add_node("tools", ToolNode([search_news]))      # runs the tool calls the model asked for
g.add_node("check", check_evidence)               # Python: are the articles recent and on topic?
g.add_node("write", write_assessment)             # model (could be a different one) + structured output
g.add_edge(START, "fetch_headlines")
g.add_edge("fetch_headlines", "choose")
g.add_conditional_edges("choose", tools_condition, {"tools": "tools", END: "check"})
g.add_edge("tools", "choose")
g.add_conditional_edges("check", enough_evidence, ["choose", "write"])  # code decides, bounded by `searches`
g.add_edge("write", END)
news_graph = g.compile()

def news_analyst_node(state: PortfolioState, runtime: Runtime[RunContext]) -> dict:
    result = news_graph.invoke({"messages": []}, context=runtime.context)
    return {"news_report": result["report"]}       # only the results go into the outer state
```

To the outer workflow nothing changes: `news_analyst_node` is one more node, wired with `add_node` and
`add_edge` like the others.
