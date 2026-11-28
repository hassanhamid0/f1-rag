"""Chunking rules: skipped sections, footnotes, tiny-section merging, context prefix."""

from f1rag.ingest.chunking import MAX_CHARS, chunk_article

TITLE = "2024 Test Grand Prix"
LONG = "The race was decided by tyre strategy. " * 15   # ~600 chars of prose
SHORT = "Practice was uneventful for most of the field."  # tiny section


def article(*sections: tuple[str, str]) -> str:
    intro = "The 2024 Test Grand Prix was a Formula One motor race held in Testland. " * 8
    return intro + "".join(f"\n\n== {name} ==\n{body}" for name, body in sections)


def test_every_chunk_has_title_and_section_prefix():
    chunks = chunk_article(TITLE, article(("Race", LONG)))
    assert chunks and all(c.content.startswith(f"{TITLE} > {c.section}: ") for c in chunks)


def test_reference_and_classification_sections_are_skipped():
    chunks = chunk_article(TITLE, article(("Race", LONG), ("References", LONG),
                                          ("Race classification", LONG)))
    assert {c.section for c in chunks} == {"Summary", "Race"}


def test_table_footnotes_are_dropped():
    footnote = "^1 – Driver X originally finished 10th, but received a 5-second penalty."
    chunks = chunk_article(TITLE, article(("Race", LONG + "\n" + footnote)))
    assert not any("originally finished 10th" in c.content for c in chunks)


def test_tiny_section_is_merged_into_the_next_one():
    chunks = chunk_article(TITLE, article(("Practice", SHORT * 2), ("Qualifying", LONG)))
    merged = [c for c in chunks if c.section == "Practice / Qualifying"]
    assert len(merged) == 1 and "Practice was uneventful" in merged[0].content


def test_long_sections_are_split_on_paragraph_boundaries():
    paragraphs = "\n".join(f"Paragraph {i}. " + "Lots of race detail here. " * 20 for i in range(6))
    chunks = [c for c in chunk_article(TITLE, article(("Race", paragraphs))) if c.section == "Race"]
    assert len(chunks) > 1
    assert all(len(c.content) < MAX_CHARS + 700 for c in chunks)  # one paragraph of overflow max
