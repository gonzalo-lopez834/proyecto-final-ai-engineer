"""Mask personal identifiers before a trace leaves the machine.

Contracts contain emails, tax ids, ID numbers and bank accounts. Tracing is useful only if it
does not become a leak, so every input and output sent to LangSmith goes through `redact_pii`.

Limits, stated honestly: this is pattern matching on well-known Argentine identifiers. It cannot
recognise a person's name or an address in free text. A DNI is only masked next to a keyword
("DNI", "documento") because a bare `1.250.000` is more likely a rent than an ID number.
"""

import re
from typing import Any

REDACTED = "[REDACTED]"

_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),  # email
    re.compile(r"\b\d{22}\b"),  # CBU
    re.compile(r"\b\d{2}-?\d{8}-?\d\b"),  # CUIT / CUIL
    re.compile(  # DNI, only with a keyword in front
        r"(?i)\b(?:D\.?N\.?I\.?|documento)\s*(?:N[°º.]?\s*)?\d[\d.]{5,9}\d\b"
    ),
    re.compile(r"\+54[\s-]?9?[\s-]?\d{2,4}[\s-]?\d{4}[\s-]?\d{4}\b"),  # phone, international
    re.compile(r"\b\d{2,4}[\s-]\d{4}[\s-]\d{4}\b"),  # phone, local
)


def redact_pii(value: Any) -> Any:
    """Return a copy of `value` with personal identifiers masked in every string inside it."""
    if isinstance(value, str):
        for pattern in _PATTERNS:
            value = pattern.sub(REDACTED, value)
        return value
    if isinstance(value, dict):
        return {key: redact_pii(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_pii(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_pii(item) for item in value)
    return value
