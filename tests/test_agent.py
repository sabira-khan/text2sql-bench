import sqlite3

import pytest

from text2sql.pipelines.agent import MAX_ROWS, query_tool


@pytest.fixture
def run_query(tmp_path):
    path = tmp_path / "numbers.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE numbers (n INTEGER)")
    conn.executemany("INSERT INTO numbers VALUES (?)", [(i,) for i in range(30)])
    conn.commit()
    conn.close()
    return query_tool(path)


def test_returns_row_count_and_rows(run_query):
    assert run_query("SELECT n FROM numbers WHERE n < 2 ORDER BY n") == "2 rows\n(0,)\n(1,)"


def test_truncates_long_results(run_query):
    output = run_query("SELECT n FROM numbers")
    lines = output.splitlines()
    assert lines[0] == "30 rows"
    assert len(lines) == MAX_ROWS + 2
    assert lines[-1] == f"... {30 - MAX_ROWS} more rows"


def test_reports_empty_results(run_query):
    assert run_query("SELECT n FROM numbers WHERE n > 100") == "0 rows"


def test_reports_errors(run_query):
    assert run_query("SELECT missing FROM numbers").startswith("error: ")


def test_rejects_writes(run_query):
    assert run_query("DELETE FROM numbers").startswith("error: ")
    assert run_query("SELECT COUNT(*) FROM numbers") == "1 rows\n(30,)"
