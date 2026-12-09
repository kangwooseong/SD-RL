"""Prompt text, step-type tagging and answer parsing. No torch here.

A "step" is one line of the model's reasoning. The models are told to write
'Step k: ...' lines and to finish with one 'Answer: ...' line.
"""

import re

INSTRUCTION = (
    "Solve the problem step by step. Write each step on its own line as 'Step 1: ...', "
    "'Step 2: ...', one short sentence per step. First read the values you need from the "
    "image, then compute. Finish with one last line 'Answer: <final answer>' that contains "
    "only the final answer."
)

TYPES = ("read", "arith", "conclude", "other")

_ANSWER = re.compile(r"^\s*(?:\*\*)?\s*(?:final\s+)?answer\s*(?:\*\*)?\s*[:：]\s*(.*)$", re.I)
_STEP = re.compile(r"^\s*(?:\*\*)?\s*step\s*\d+", re.I)
# "45 - 30", "12+3", "= 15"; a bare "2010-2015" is a range, not arithmetic
_OP = re.compile(r"\d\s*[+*/×÷=]\s*\(?-?\d|\d\s+[-−x]\s+\(?-?\d")
_ARITH_WORDS = re.compile(
    r"\b(sum|add|adding|plus|subtract|minus|difference|multiply|times|divide|divided|"
    r"average|mean|median|total|ratio|percent(?:age)? (?:change|increase|decrease))\b"
)
_READ_WORDS = re.compile(
    r"\b(axis|chart|graph|plot|bar|bars|line|legend|label|labels|table|figure|image|picture|"
    r"diagram|map|shows?|shown|read|reads|reading|value (?:of|for)|unit|units|according to)\b"
)
_UNIT = re.compile(r"[%$€£]|\b(thousand|million|billion|trillion|percent|kg|km|cm|mm|usd)\b", re.I)


def build_prompt(question):
    return f"{question.strip()}\n\n{INSTRUCTION}"


def is_final(text):
    """True if any line of `text` is the 'Answer:' line."""
    return any(_ANSWER.match(line) for line in text.splitlines())


def step_type(text):
    """Heuristic tag for one step. Check it by eye on real outputs before trusting gate 3."""
    t = text.strip()
    if _ANSWER.match(t):
        return "conclude"
    low = t.lower()
    if _OP.search(low):
        return "arith"
    if _READ_WORDS.search(low):
        return "read"
    if _ARITH_WORDS.search(low):
        return "arith"
    return "other"


def has_digit(text):
    return any(c.isdigit() for c in text)


def has_unit(text):
    return bool(_UNIT.search(text))


def extract_answer(text):
    """Text after the last 'Answer:' line, or None if the model never wrote one."""
    found = None
    for line in text.splitlines():
        m = _ANSWER.match(line)
        if m:
            found = m.group(1)
    if found is None:
        return None
    found = found.strip().strip("*").strip()
    if len(found) > 1 and found.endswith("."):
        found = found[:-1]
    return found.strip().strip("\"'").strip()


def split_steps(text):
    return [line for line in text.splitlines() if line.strip()]


def format_ok(text):
    """Did the model follow the format (at least one 'Step' line and an 'Answer:' line)?"""
    lines = split_steps(text)
    return any(_STEP.match(line) for line in lines) and is_final(text)
