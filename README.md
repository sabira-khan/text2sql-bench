# text2sql-bench

A small, reproducible harness for measuring text-to-SQL pipelines on [BIRD Mini-Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev) (SQLite, 500 questions) with the official execution accuracy metric.

The first result: giving Claude Haiku 5.5 a read-only database tool raises execution accuracy from **60.6% to 73.8%**, for about $1.17 across all 500 questions.

## Results

| Pipeline | Execution accuracy | Invalid SQL / timeouts | Cost (500 questions) | Median latency |
|---|---|---|---|---|
| `baseline`: the official fixed prompt, one call | 60.6% | 1 / 2 | $0.47 | 4.7 s |
| `agent`: DSPy ReAct with a `run_query` tool | 73.8% | 0 / 0 | $1.17 | 9.3 s |
| `graph`: LangGraph plan, probe, write, run, review | **75.2%** | 0 / 0 | $1.43 | 12.2 s |

Model: `claude-haiku-5-5` for all three. The published BIRD Mini-Dev baseline for Haiku 5.5 is 59.6%, so the baseline here reproduces it to within one point.

Compared question by question, the agent fixes 104 questions the baseline gets wrong and breaks 38 it gets right. An exact McNemar test on those pairs gives p = 2.8e-8.

The graph pipeline scores 1.4 points above the agent, but that gap is not significant: it fixes 46 questions the agent gets wrong and breaks 39 it gets right (p = 0.52). Against the baseline it fixes 106 and breaks 33 (p = 4.0e-10). It costs about 22% more than the agent, because the plan step and the probe results add tokens to every question.

Run `uv run python -m text2sql.compare agent-claude-haiku-5-5 graph-claude-haiku-5-5` to repeat any of these comparisons.

Summaries for each run are in [`results/`](results/).

## What the agent does differently

Most baseline failures are not broken SQL. In 144 of 197 wrong answers, the query runs and returns the right shape, but with the wrong values. The model guesses how values are stored: how a category is spelled, whether a percentage column holds 0.70 or 70, or what format an ID uses.

The agent gets the same official prompt, plus one tool. `run_query` runs read-only SQL against the database and returns up to 20 rows. The agent uses it to look up real values and test its query before submitting. It makes about three model calls per question.

Example (question 6): the question asks for schools serving kindergarten to 9th grade in Los Angeles. The baseline filters on `Low Grade = 'K' AND High Grade = '9'` and gets no rows. The agent queries the grade columns, finds the stored value `GSserved = 'K-9'`, and filters on that. It still gets this question wrong, because it returns the stored percentage column, which holds fractions, while the hint asks for counts divided by enrollment times 100. That is the kind of error the next stage targets.

## The graph pipeline

`graph` runs the same official prompt through a fixed [LangGraph](https://github.com/langchain-ai/langgraph) workflow instead of letting the model choose its own tool calls:

1. **plan**: the model names the tables and columns it needs and writes up to 5 probe queries that check how values are stored.
2. **probe**: the probes run read-only, with no model call, and their first 20 rows are kept.
3. **write**: the model writes the query with the probe results in front of it.
4. **run**: the query runs read-only.
5. **review**: the model sees the result or the error and either accepts the query or returns a corrected one, which runs again. At most 2 revisions.

Most questions take 3 model calls (427 of 500) and the rest take 4 or 5. Because each step is recorded, it can be measured on its own. The review step revised 47 queries. Compared with the query first written, those revisions fixed 12 answers and broke 8, so most of the gain over the baseline comes from probing values before writing, the same thing the agent does with its tool.

## How it is measured

- **Data**: BIRD Mini-Dev 1024 release, SQLite, question IDs 0 to 499, using the official fixed prompts from `baseline_inference/`.
- **Metric**: execution accuracy as in the official evaluation. A prediction is correct when its result rows, as a set, equal the gold query's result rows. Queries run read-only with a 30 second timeout.
- **Cost**: computed from token usage reported by the API. Every run has a spend cap (`--spend-cap`, $5 by default), and a run stops if the API does not report usage, so spend cannot go untracked.
- **Resuming**: results are written per question, and a rerun skips questions that are already done.

## Caveats

- Each number comes from a single run. LLM output varies between runs, and the 38 regressions above are partly that variance.
- In this data release, 460 of the 500 questions are labelled `challenging`. The per-difficulty split in the summaries is therefore not comparable with older BIRD papers. The overall score is.
- Strict set equality counts tiny floating point differences as wrong, for example `0.9049079754601227` against `0.904907975460123`. This matches the official metric and is kept as is.

## Reproduce

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
./scripts/fetch_data.sh                # about 1.4 GB of SQLite databases
uv sync
uv run pytest

echo "ANTHROPIC_API_KEY=..." > .env    # gitignored
uv run --env-file .env python -m text2sql.run --pipeline baseline
uv run --env-file .env python -m text2sql.run --pipeline agent
uv run --env-file .env python -m text2sql.run --pipeline graph
```

Useful flags: `--limit 10` for a quick check, `--workers 8` for parallel requests, `--spend-cap 2` to set a dollar limit, and `--model` for any model [DSPy](https://dspy.ai) supports. To run a local model through an OpenAI-compatible server, install the optional group with `uv sync --group local` and pass `--api-base`.

## Layout

```
text2sql/
  data.py          loads questions, gold SQL and the official prompts
  execute.py       read-only execution with timeout, result comparison, SQL extraction
  run.py           CLI: runs a pipeline, tracks cost, writes results/<name>.jsonl and .summary.json
  compare.py       exact McNemar test between two runs, question by question
  pricing.py       per-token prices
  pipelines/
    baseline.py    one call with the official prompt
    agent.py       DSPy ReAct agent with the run_query tool
    graph.py       LangGraph pipeline: plan, probe, write, run, review and revise
```

## Next

1. Split the 500 questions into a tuning set and a held-out test set.
2. Optimise the agent with DSPy on the tuning set, and report baseline, agent and optimised agent on the same held-out questions.

## License

Code: MIT. BIRD data is not included in this repository. It is downloaded by `scripts/fetch_data.sh` and is licensed CC BY-SA 4.0 by its authors.
