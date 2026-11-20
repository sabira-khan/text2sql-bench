import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DATABASES = ROOT / "data" / "dev_databases"


@dataclass(frozen=True)
class Example:
    question_id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str
    prompt: str

    @property
    def db_path(self) -> Path:
        return DATABASES / self.db_id / f"{self.db_id}.sqlite"


def load_examples(limit: int | None = None, ids: list[int] | None = None) -> list[Example]:
    rows = [json.loads(line) for line in (RAW / "baseline" / "mini_dev_sqlite.jsonl").open()]
    examples = [
        Example(
            question_id=row["question_id"],
            db_id=row["db_id"],
            question=row["question"],
            evidence=row["evidence"],
            gold_sql=row["SQL"],
            difficulty=row["difficulty"],
            prompt=row["prompt"],
        )
        for row in rows
    ]
    if ids is not None:
        wanted = set(ids)
        examples = [e for e in examples if e.question_id in wanted]
    return examples[:limit] if limit else examples


def load_schemas() -> dict[str, str]:
    return json.loads((RAW / "baseline" / "schemas" / "sqlite.json").read_text())
