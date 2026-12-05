"""Read the legal corpus (Markdown files in data/corpus) and split it into one chunk per article.

The unit of retrieval is the article, not an arbitrary window of characters: that is what lets an
answer say "art. 1198 CCyC" and what keeps each article tied to its currency (in force, amended
or repealed). Parsing is strict on purpose: an entry whose status cannot be understood is an
error, never a guess, because citing a repealed article as current is the worst failure here.
"""

import re
import unicodedata
from datetime import date
from pathlib import Path

from pydantic import Field

from tenant_copilot.domain.models import DomainModel, LegalStatus

# Not a legal document: provenance notes for the corpus files.
NON_CORPUS_FILES = frozenset({"SOURCES.md"})

REQUIRED_FRONT_MATTER = ("corpus", "norma", "fuente", "fecha_consulta")


class LegalChunk(DomainModel):
    """One retrievable unit of legislation, with everything needed to cite it."""

    id: str = Field(min_length=1, description="Stable unique id, e.g. 'ccyc_locacion:1198'.")
    corpus: str
    law: str
    article: str | None = None
    section: str | None = None
    topic: str | None = None
    title: str
    status: LegalStatus
    status_detail: str = Field(description="Original 'estado' text, for citing the change.")
    text: str = Field(min_length=1)
    source_url: str
    retrieved_on: date


def parse_corpus_document(text: str) -> list[LegalChunk]:
    """Split one corpus document (front matter + `## ` entries) into chunks."""
    front, body_lines = _split_front_matter(text)
    for key in REQUIRED_FRONT_MATTER:
        if key not in front:
            raise ValueError(f"front matter is missing required key {key!r}")
    retrieved_on = date.fromisoformat(front["fecha_consulta"])

    chunks: list[LegalChunk] = []
    for title, lines in _split_entries(body_lines):
        meta, entry_text = _split_entry(lines)
        estado = meta.get("estado") or front.get("estado")
        if not estado:
            raise ValueError(f"entry {title!r} has no 'estado' line")
        article = meta.get("articulo")
        topic = meta.get("tema")
        chunks.append(
            LegalChunk(
                id=f"{front['corpus']}:{_slug(article or topic or title)}",
                corpus=front["corpus"],
                law=meta.get("norma") or front["norma"],
                article=article,
                section=meta.get("seccion"),
                topic=topic,
                title=title,
                status=_status_from(estado, title),
                status_detail=estado,
                text=entry_text,
                source_url=front["fuente"],
                retrieved_on=retrieved_on,
            )
        )
    return chunks


def load_corpus(directory: Path) -> list[LegalChunk]:
    """Load every corpus document in a directory; chunk ids must be unique across all of them."""
    chunks: list[LegalChunk] = []
    seen: set[str] = set()
    for path in sorted(directory.glob("*.md")):
        if path.name in NON_CORPUS_FILES:
            continue
        for chunk in parse_corpus_document(path.read_text(encoding="utf-8")):
            if chunk.id in seen:
                raise ValueError(f"duplicate chunk id {chunk.id!r} (file {path.name})")
            seen.add(chunk.id)
            chunks.append(chunk)
    return chunks


def _split_front_matter(text: str) -> tuple[dict[str, str], list[str]]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("document must start with a '---' front matter block")
    for end in range(1, len(lines)):
        if lines[end].strip() == "---":
            return _parse_pairs(lines[1:end]), lines[end + 1 :]
    raise ValueError("front matter block is not closed with '---'")


def _parse_pairs(lines: list[str]) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for line in lines:
        key, separator, value = line.strip().removeprefix("- ").partition(":")
        if separator:
            pairs[key.strip()] = value.strip()
    return pairs


def _split_entries(lines: list[str]) -> list[tuple[str, list[str]]]:
    entries: list[tuple[str, list[str]]] = []
    for line in lines:
        if line.startswith("## "):
            entries.append((line[3:].strip(), []))
        elif entries:
            entries[-1][1].append(line)
    return entries


def _split_entry(lines: list[str]) -> tuple[dict[str, str], str]:
    """Leading '- key: value' lines are metadata; everything after them is the article text."""
    meta_lines: list[str] = []
    index = 0
    while index < len(lines) and lines[index].startswith("- "):
        meta_lines.append(lines[index])
        index += 1
    return _parse_pairs(meta_lines), "\n".join(lines[index:]).strip()


def _status_from(estado: str, title: str) -> LegalStatus:
    normalized = estado.strip().lower()
    if normalized.startswith("derog"):
        return LegalStatus.REPEALED
    if normalized.startswith("vigente"):
        return LegalStatus.AMENDED if "sustituid" in normalized else LegalStatus.IN_FORCE
    raise ValueError(f"unrecognized 'estado' {estado!r} in entry {title!r}")


def _slug(value: str) -> str:
    ascii_only = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_only.lower()).strip("-")
