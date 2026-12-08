import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from dspy.utils import DummyLM

from text2sql.pipelines import graph


@pytest.fixture
def example(tmp_path):
    path = tmp_path / "schools.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE schools (name TEXT, grades TEXT)")
    conn.executemany("INSERT INTO schools VALUES (?, ?)", [("A", "K-9"), ("B", "K-12"), ("C", "K-9")])
    conn.commit()
    conn.close()
    return SimpleNamespace(prompt="Which schools serve K to 9?", db_path=path)


def plan_answer(*probes):
    return {"tables_and_columns": "schools.name, schools.grades", "probe_queries": json.dumps(list(probes))}


def steps(raw):
    return [(s["step"], s.get("verdict")) for s in json.loads(raw)]


def test_accepts_a_correct_first_query(example):
    lm = DummyLM([
        plan_answer("SELECT DISTINCT grades FROM schools"),
        {"sql": "SELECT name FROM schools WHERE grades = 'K-9'"},
        {"verdict": "accept", "sql_out": "SELECT name FROM schools WHERE grades = 'K-9'"},
    ])
    sql, raw = graph.generate(example, lm)
    assert sql == "SELECT name FROM schools WHERE grades = 'K-9'"
    assert steps(raw) == [("plan", None), ("write", None), ("review", "accept")]
    assert len(lm.history) == 3


def test_revises_a_query_that_fails(example):
    lm = DummyLM([
        plan_answer(),
        {"sql": "SELECT name FROM school"},
        {"verdict": "revise", "sql_out": "SELECT name FROM schools WHERE grades = 'K-9'"},
        {"verdict": "accept", "sql_out": "SELECT name FROM schools WHERE grades = 'K-9'"},
    ])
    sql, raw = graph.generate(example, lm)
    assert sql == "SELECT name FROM schools WHERE grades = 'K-9'"
    assert steps(raw) == [("plan", None), ("write", None), ("review", "revise"), ("review", "accept")]


def test_stops_after_the_revision_cap(example):
    lm = DummyLM([
        plan_answer(),
        {"sql": "SELECT 1"},
        {"verdict": "revise", "sql_out": "SELECT 2"},
        {"verdict": "revise", "sql_out": "SELECT 3"},
        {"verdict": "revise", "sql_out": "SELECT 4"},
    ])
    sql, raw = graph.generate(example, lm)
    assert sql == "SELECT 3"
    assert len(lm.history) == 2 + graph.MAX_REVISIONS


def test_revise_with_the_same_query_counts_as_accept(example):
    lm = DummyLM([
        plan_answer(),
        {"sql": "SELECT name FROM schools"},
        {"verdict": "revise", "sql_out": "SELECT name FROM schools"},
    ])
    sql, raw = graph.generate(example, lm)
    assert sql == "SELECT name FROM schools"
    assert steps(raw)[-1] == ("review", "accept")


def test_probe_results_reach_the_writer(example):
    state = graph.probe({"probes": ["SELECT DISTINCT grades FROM schools ORDER BY grades", "SELECT nope"], "db_path": example.db_path})
    assert "2 rows\n('K-12',)\n('K-9',)" in state["probe_results"]
    assert "error: " in state["probe_results"]


def test_caps_probe_count(example):
    lm = DummyLM([plan_answer(*[f"SELECT {i}" for i in range(9)])])
    state = graph.plan({"prompt": example.prompt}, {"configurable": {"lm": lm}})
    assert len(state["probes"]) == graph.MAX_PROBES


def test_describe_rejects_writes(example):
    assert graph.describe("DELETE FROM schools", Path(example.db_path)).startswith("error: ")
