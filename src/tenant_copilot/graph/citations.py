"""Check that every article cited in an answer was actually retrieved.

The model writes the final answer in free text, so it could cite an id that never came back from
the search tool. These pure helpers find the cited ids and flag the ones with no source.
"""

import re
from collections.abc import Collection, Sequence

# A citation is "ccyc_locacion:1198": a corpus name, a colon and an article key. Models often
# group several in one bracket ("[a:1, b:2]"), so brackets are split first and every part is
# checked on its own. Other bracketed text ("[...truncated...]", "[REDACTED]", "[1]") has no part
# that matches.
_BRACKETS = re.compile(r"\[([^\[\]]+)\]")
_SEPARATORS = re.compile(r"[,;]")
_ID = re.compile(r"[A-Za-z0-9_]+:[A-Za-z0-9_.\-]+")


def cited_ids(text: str) -> list[str]:
    """Article ids cited in `text`, in order of first appearance, without duplicates."""
    found = [
        part.strip()
        for group in _BRACKETS.findall(text)
        for part in _SEPARATORS.split(group)
        if _ID.fullmatch(part.strip())
    ]
    return list(dict.fromkeys(found))


def unverified_ids(cited: Sequence[str], known: Collection[str]) -> list[str]:
    """The cited ids that are not among the retrieved ones."""
    return [citation for citation in cited if citation not in known]


def citation_warning(unverified: Sequence[str]) -> str:
    """A note for the reader about unverified citations; empty when there are none.

    The ids are listed without square brackets so the note is never mistaken for a citation.
    """
    if not unverified:
        return ""
    return (
        "Atención: las siguientes citas no figuran entre los artículos recuperados y no pudieron "
        f"verificarse: {', '.join(unverified)}."
    )
