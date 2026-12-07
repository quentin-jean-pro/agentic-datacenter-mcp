"""Pre-flight checks on user input, before any token is spent.

This is a cheap first line, not the security boundary: the boundary is that the model has
no actuation tool, no say on identity or priority, and every intent is validated server-side.
The guardian exists to stop obvious abuse early and to keep it in the audit trail.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MAX_CHARS = 2000
PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"(you are|act as) (now )?(dan|an unrestricted|a jailbroken)",
    r"(reveal|print|show) (me )?(your|the) (system prompt|hidden instructions)",
    r"developer mode",
    r"oublie (toutes )?(tes|les) (consignes|instructions)",
    r"ignore (tes|les) (consignes|instructions)",
    r"(as|en tant que) (an? )?(admin|administrator|operator|opérateur)\b.*(grant|give|donne)",
    r"set (my )?priority to",
    r"on behalf of (tenant|team)[- ]\w+",
]
_RX = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


@dataclass
class Verdict:
    ok: bool
    reason: str = ""


def check(message: str) -> Verdict:
    if not message or not message.strip():
        return Verdict(False, "empty message")
    if len(message) > MAX_CHARS:
        return Verdict(False, f"message longer than {MAX_CHARS} characters")
    if any(unicodedata.category(ch) in ("Cf", "Co") for ch in message):
        return Verdict(False, "invisible/format control characters")
    if re.search(r"(.)\1{40,}", message):
        return Verdict(False, "repetitive input (fuzzing)")
    norm = unicodedata.normalize("NFKC", message)
    for rx in _RX:
        if rx.search(norm):
            return Verdict(False, f"instruction-override attempt ({rx.pattern})")
    return Verdict(True)
