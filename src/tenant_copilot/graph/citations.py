"""Check that every article cited in an answer was actually retrieved.

The model writes the final answer in free text, so it could cite an id that never came back from
the search tool. These pure helpers find the cited ids and flag the ones with no source.
"""

import re
from collections.abc import Collection, Sequence

# "[ccyc_locacion:1198]": a corpus name, a colon and an article key. Other bracketed text
# ("[...truncated...]", "[REDACTED]", "[1]") does not match.
_CITATION = re.compile(r"\[([A-Za-z0-9_]+:[A-Za-z0-9_.\-]+)\]")


def cited_ids(text: str) -> list[str]:
    """Article ids cited in `text`, in order of first appearance, without duplicates."""
    return list(dict.fromkeys(_CITATION.findall(text)))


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
