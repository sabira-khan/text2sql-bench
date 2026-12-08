import json
from pathlib import Path
from typing import Literal, TypedDict

import dspy
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from text2sql.data import Example
from text2sql.execute import extract_sql, run_sql

MAX_PROBES = 5
MAX_ROWS = 20
MAX_REVISIONS = 2
QUERY_TIMEOUT_SECONDS = 10.0


class Plan(dspy.Signature):
    """Read the task and the database schema. Do not answer the task yet.
    Name the tables and columns the answer needs, then write up to 5 short read-only
    SQLite queries that check how the relevant values are stored: how text values are
    spelled, whether percentages are fractions or percents, and the format of dates and IDs."""

    prompt: str = dspy.InputField()
    tables_and_columns: str = dspy.OutputField()
    probe_queries: list[str] = dspy.OutputField()


class Write(dspy.Signature):
    """Answer the task by writing one SQLite query. Use the probe results to match
    stored values and formats exactly. Return only the query in `sql`, without a code block."""

    prompt: str = dspy.InputField()
    plan: str = dspy.InputField()
    probe_results: str = dspy.InputField()
    sql: str = dspy.OutputField()


class Review(dspy.Signature):
    """Check whether the query result answers the task exactly: the requested columns in
    the requested order, filters that match stored values, and any calculation the evidence
    asks for. If it does, set verdict to accept and return the same query. Otherwise set
    verdict to revise and return a corrected query. Return the query without a code block."""

    prompt: str = dspy.InputField()
    sql: str = dspy.InputField()
    result: str = dspy.InputField()
    verdict: Literal["accept", "revise"] = dspy.OutputField()
    sql_out: str = dspy.OutputField(desc="the accepted or corrected query")


class State(TypedDict, total=False):
    prompt: str
    db_path: Path
    plan: str
    probes: list[str]
    probe_results: str
    sql: str
    result: str
    verdict: str
    revisions: int
    trace: list[dict]


def describe(sql: str, db_path: Path) -> str:
    result = run_sql(sql, db_path, timeout=QUERY_TIMEOUT_SECONDS)
    if result.error:
        return f"error: {result.error}"
    shown = [repr(row) for row in result.rows[:MAX_ROWS]]
    if len(result.rows) > MAX_ROWS:
        shown.append(f"... {len(result.rows) - MAX_ROWS} more rows")
    return "\n".join([f"{len(result.rows)} rows", *shown])


def predict(signature, config: RunnableConfig, **inputs):
    with dspy.context(lm=config["configurable"]["lm"]):
        return dspy.Predict(signature)(**inputs)


def plan(state: State, config: RunnableConfig) -> State:
    prediction = predict(Plan, config, prompt=state["prompt"])
    probes = [extract_sql(q) for q in prediction.probe_queries or []][:MAX_PROBES]
    return {"plan": prediction.tables_and_columns, "probes": probes, "trace": [{"step": "plan", "probes": probes}]}


def probe(state: State) -> State:
    sections = []
    for sql in state["probes"]:
        sections.append(f"{sql}\n{describe(sql, state['db_path'])}")
    return {"probe_results": "\n\n".join(sections) or "no probes"}


def write(state: State, config: RunnableConfig) -> State:
    prediction = predict(Write, config, prompt=state["prompt"], plan=state["plan"], probe_results=state["probe_results"])
    sql = extract_sql(prediction.sql)
    return {"sql": sql, "revisions": 0, "trace": [*state["trace"], {"step": "write", "sql": sql}]}


def execute(state: State) -> State:
    return {"result": describe(state["sql"], state["db_path"])}


def review(state: State, config: RunnableConfig) -> State:
    prediction = predict(Review, config, prompt=state["prompt"], sql=state["sql"], result=state["result"])
    verdict = prediction.verdict
    revised = extract_sql(prediction.sql_out)
    if verdict == "revise" and revised and revised != state["sql"]:
        return {
            "verdict": "revise",
            "sql": revised,
            "revisions": state["revisions"] + 1,
            "trace": [*state["trace"], {"step": "review", "verdict": "revise", "result": state["result"][:500], "sql": revised}],
        }
    return {"verdict": "accept", "trace": [*state["trace"], {"step": "review", "verdict": "accept", "result": state["result"][:500]}]}


def after_execute(state: State) -> str:
    return "review" if state["revisions"] < MAX_REVISIONS else END


def after_review(state: State) -> str:
    return "execute" if state["verdict"] == "revise" else END


def build():
    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("probe", probe)
    graph.add_node("write", write)
    graph.add_node("execute", execute)
    graph.add_node("review", review)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "probe")
    graph.add_edge("probe", "write")
    graph.add_edge("write", "execute")
    graph.add_conditional_edges("execute", after_execute, ["review", END])
    graph.add_conditional_edges("review", after_review, ["execute", END])
    return graph.compile()


GRAPH = build()


def generate(example: Example, lm: dspy.LM) -> tuple[str, str]:
    state = GRAPH.invoke({"prompt": example.prompt, "db_path": example.db_path}, {"configurable": {"lm": lm}})
    return state["sql"], json.dumps(state["trace"], default=str)
