import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class Execution:
    rows: list[tuple] | None
    error: str | None
    seconds: float

    @property
    def ok(self) -> bool:
        return self.error is None


def run_sql(sql: str, db_path: Path, timeout: float = TIMEOUT_SECONDS) -> Execution:
    started = time.monotonic()
    deadline = started + timeout
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        rows = conn.execute(sql).fetchall()
        return Execution(rows, None, time.monotonic() - started)
    except sqlite3.OperationalError as e:
        error = "timeout" if time.monotonic() > deadline else str(e)
        return Execution(None, error, time.monotonic() - started)
    except sqlite3.Error as e:
        return Execution(None, str(e), time.monotonic() - started)
    except Exception as e:
        return Execution(None, f"{type(e).__name__}: {e}", time.monotonic() - started)
    finally:
        conn.close()


def same_result(predicted: Execution, gold: Execution) -> bool:
    return predicted.ok and gold.ok and set(predicted.rows) == set(gold.rows)


SQL_BLOCK = re.compile(r"```(?:sql|sqlite)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str:
    blocks = SQL_BLOCK.findall(text or "")
    sql = blocks[-1] if blocks else (text or "")
    return sql.strip().rstrip(";").strip()
