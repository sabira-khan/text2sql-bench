import sqlite3

import pytest

from text2sql.execute import extract_sql, run_sql, same_result


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE orders (id INTEGER, total REAL);"
        "INSERT INTO orders VALUES (1, 10.0), (2, 25.5), (3, 25.5);"
    )
    conn.commit()
    conn.close()
    return path


def test_matches_regardless_of_row_order(db):
    gold = run_sql("SELECT id FROM orders ORDER BY id", db)
    predicted = run_sql("SELECT id FROM orders ORDER BY id DESC", db)
    assert same_result(predicted, gold)


def test_compares_as_sets_like_the_official_metric(db):
    gold = run_sql("SELECT DISTINCT total FROM orders", db)
    predicted = run_sql("SELECT total FROM orders", db)
    assert same_result(predicted, gold)


def test_extra_column_is_wrong(db):
    gold = run_sql("SELECT id FROM orders", db)
    predicted = run_sql("SELECT id, total FROM orders", db)
    assert not same_result(predicted, gold)


def test_invalid_sql_is_wrong_not_a_crash(db):
    predicted = run_sql("SELECT nope FROM orders", db)
    assert not predicted.ok
    assert not same_result(predicted, run_sql("SELECT id FROM orders", db))


def test_database_is_read_only(db):
    result = run_sql("DELETE FROM orders", db)
    assert not result.ok
    assert len(run_sql("SELECT * FROM orders", db).rows) == 3


def test_slow_query_times_out(db):
    slow = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n"
    result = run_sql(slow, db, timeout=0.3)
    assert result.error == "timeout"


def test_extracts_last_sql_block():
    text = "Draft:\n```sql\nSELECT 1\n```\nFinal:\n```sql\nSELECT id FROM orders;\n```"
    assert extract_sql(text) == "SELECT id FROM orders"


def test_falls_back_to_raw_text():
    assert extract_sql("SELECT 1;") == "SELECT 1"
