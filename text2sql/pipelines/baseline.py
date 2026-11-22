import dspy
from dspy.lm15 import Message, Request

from text2sql.data import Example
from text2sql.execute import extract_sql


def generate(example: Example, lm: dspy.LM) -> tuple[str, str]:
    response = lm(Request(model=lm.model, messages=[Message.user(example.prompt)]))
    text = response.text or ""
    return extract_sql(text), text
