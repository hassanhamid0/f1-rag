"""Split an article into chunks small enough to search and to fit in an LLM prompt.

Strategy ("structure-aware chunking"):
  1. Split the article on its section headings, so a chunk never mixes e.g. Qualifying and Race.
  2. Drop sections with no useful prose (references, results tables, links) and table footnotes.
     Merge very short sections into the next one, so no chunk is mostly heading.
  3. Pack paragraphs into chunks of up to MAX_CHARS. We split on paragraph boundaries, never
     mid-sentence, so every chunk reads as coherent text.
  4. Prefix each chunk with its article title and section. A paragraph like "He retired on
     lap 12" is meaningless alone; "2024 Italian Grand Prix > Race: He retired on lap 12"
     gives both the embedding model and the LLM the missing context.
"""

import re
from dataclasses import dataclass

MAX_CHARS = 1200  # about 250-300 tokens: specific enough to match a question, big enough for context
MIN_CHARS = 80    # ignore fragments like empty headings or leftover table captions
MIN_SECTION_CHARS = 400  # shorter sections are merged into the next one

SKIP_SECTIONS = {
    "see also", "references", "notes", "external links", "footnotes", "bibliography",
    "race classification", "qualifying classification", "sprint classification",
    "sprint qualifying classification", "championship standings after the race",
    "championship standings before the race", "final championship standings",
}

HEADING = re.compile(r"^(=+)\s*(.+?)\s*\1\s*$", re.MULTILINE)


@dataclass
class Chunk:
    section: str
    content: str


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (section_title, body) pairs. Text before the first heading is the 'Summary'."""
    sections, last_title, last_end = [], "Summary", 0
    for match in HEADING.finditer(text):
        sections.append((last_title, text[last_end:match.start()]))
        last_title, last_end = match.group(2), match.end()
    sections.append((last_title, text[last_end:]))
    return sections


def chunk_article(title: str, text: str) -> list[Chunk]:
    chunks = []
    # Sections shorter than MIN_SECTION_CHARS are carried forward and merged into the next
    # section. Otherwise a tiny chunk is mostly its "Title > Section:" prefix, so its
    # embedding means little more than "this race" and it outranks substantive chunks.
    carried_label, carried_paragraphs = None, []

    for section, body in split_sections(text):
        if section.lower() in SKIP_SECTIONS or "classification" in section.lower():
            continue
        paragraphs = [
            p.strip() for p in body.split("\n")
            # Lines starting with '^' are footnotes left over from results tables
            # ("^1 - Gasly received a 5-second penalty..."): noise, not prose.
            if len(p.strip()) >= MIN_CHARS and not p.strip().startswith("^")
        ]
        if not paragraphs:
            continue
        if carried_paragraphs:
            section = f"{carried_label} / {section}"
            paragraphs = carried_paragraphs + paragraphs
            carried_label, carried_paragraphs = None, []
        if sum(len(p) for p in paragraphs) < MIN_SECTION_CHARS:
            carried_label, carried_paragraphs = section, paragraphs
            continue
        chunks.extend(_pack(title, section, paragraphs))

    if carried_paragraphs:  # a short final section: keep it rather than lose it
        chunks.extend(_pack(title, carried_label, carried_paragraphs))
    return chunks


def _pack(title: str, section: str, paragraphs: list[str]) -> list[Chunk]:
    """Pack whole paragraphs into chunks of up to MAX_CHARS, each prefixed with its context."""
    chunks, current = [], ""
    for paragraph in paragraphs:
        # Start a new chunk when this paragraph would overflow, unless the current chunk is
        # still too short to stand alone (then accept one slightly oversized chunk).
        if len(current) >= MIN_SECTION_CHARS and len(current) + len(paragraph) > MAX_CHARS:
            chunks.append(Chunk(section, f"{title} > {section}: {current}"))
            current = ""
        current = f"{current}\n{paragraph}" if current else paragraph
    if current:
        chunks.append(Chunk(section, f"{title} > {section}: {current}"))
    return chunks
