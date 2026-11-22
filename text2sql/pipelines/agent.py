import json
from pathlib import Path

import dspy

from text2sql.data import Example
from text2sql.execute import extract_sql, run_sql

MAX_ROWS = 20
QUERY_TIMEOUT_SECONDS = 10.0


class WriteSQL(dspy.Signature):
    """Answer the task by writing one SQLite query.

    Before answering, use run_query to look at real values and formats in the database:
    check how text values are spelled, whether stored percentages are fractions or
    percents, and whether your joins and filters return rows. Then test your final query.
    Return only the final query in `sql`, without a code block."""

    prompt: str = dspy.InputField()
    sql: str = dspy.OutputField()


def query_tool(db_path: Path):
    def run_query(sql: str) -> str:
        """Run a read-only SQLite query on the database and return up to 20 rows."""
        result = run_sql(sql, db_path, timeout=QUERY_TIMEOUT_SECONDS)
        if result.error:
            return f"error: {result.error}"
        shown = result.rows[:MAX_ROWS]
        lines = [repr(row) for row in shown]
        if len(result.rows) > MAX_ROWS:
            lines.append(f"... {len(result.rows) - MAX_ROWS} more rows")
        return f"{len(result.rows)} rows\n" + "\n".join(lines) if lines else "0 rows"

    return run_query


def generate(example: Example, lm: dspy.LM) -> tuple[str, str]:
    agent = dspy.ReAct(WriteSQL, tools=[query_tool(example.db_path)], max_iters=8)
    with dspy.context(lm=lm):
        prediction = agent(prompt=example.prompt)
    raw = json.dumps(prediction.toDict(), default=str)
    return extract_sql(prediction.sql), raw
