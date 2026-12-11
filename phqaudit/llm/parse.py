# Parse model output into item scores, and read answer probabilities from logprobs.
import json
import math
import re

from ..data import ITEMS

_DIGITS = ("0", "1", "2", "3")
_KEY = re.compile(r'"(q[1-9])"\s*:\s*$')


def _json_objects(text):
    # Yield every top-level {...} block in text, outermost first.
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                yield text[start:i + 1]


def _coerce(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) and float(v).is_integer() and 0 <= v <= 3:
        return int(v)
    if isinstance(v, str) and v.strip() in _DIGITS:
        return int(v.strip())
    return None


def parse_items(text):
    # -> (scores, status); status is ok, partial or invalid.
    for block in _json_objects(text or ""):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not any(k in obj for k in ITEMS):
            continue
        scores = {k: _coerce(obj.get(k)) for k in ITEMS}
        n_ok = sum(v is not None for v in scores.values())
        return scores, "ok" if n_ok == len(ITEMS) else "partial"
    return {k: None for k in ITEMS}, "invalid"


def _complete_row_objects(text):
    # Innermost {...} blocks, so complete rows survive a truncated outer object.
    out = []
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            s = {k: _coerce(obj.get(k)) for k in ITEMS}
            if all(v is not None for v in s.values()):
                out.append(s)
    return out


def parse_rows(text):
    # Arm A0: {"rows": [{q1..q9}, ...]} -> list of complete score dicts (complete rows only
    # if the output was cut off).
    if not any(True for _ in _json_objects(text or "")):
        return _complete_row_objects(text)
    for block in _json_objects(text or ""):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        rows = obj.get("rows") if isinstance(obj, dict) else None
        if isinstance(rows, list):
            out = []
            for r in rows:
                if isinstance(r, dict):
                    s = {k: _coerce(r.get(k)) for k in ITEMS}
                    if all(v is not None for v in s.values()):
                        out.append(s)
            return out
    return []


def item_distributions(logprobs):
    # P(0..3) at each item's value token (last occurrence), plus the digit mass.
    out, text = {}, ""
    for tok in logprobs or []:
        m = _KEY.search(text)
        if m and tok["token"].strip() in _DIGITS:
            p = dict.fromkeys(_DIGITS, 0.0)
            for c in tok.get("top_logprobs") or [tok]:
                t = c["token"].strip()
                if t in p:
                    p[t] += math.exp(c["logprob"])
            mass = sum(p.values())
            if mass > 0:
                out[m.group(1)] = {"p": [p[d] / mass for d in _DIGITS], "digit_mass": mass}
        text += tok["token"]
    return out
