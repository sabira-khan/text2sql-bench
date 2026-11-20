import dspy

from text2sql.data import Example
from text2sql.execute import extract_sql


def generate(example: Example, lm: dspy.LM) -> tuple[str, str]:
    outputs = lm(messages=[{"role": "user", "content": example.prompt}])
    text = outputs[0] if outputs else ""
    if isinstance(text, dict):
        text = text.get("text", "")
    return extract_sql(text), text
