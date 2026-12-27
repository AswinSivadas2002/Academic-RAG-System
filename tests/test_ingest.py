from app.ingest import CHUNK_CHARS, clean_pages, make_chunks, split_text


def test_header_on_every_page_is_removed():
    pages = [f"Course Name\nThis page is about topic {i}" for i in range(6)]
    assert clean_pages(pages)[2] == "This page is about topic 2"


def test_short_document_keeps_repeated_lines():
    assert clean_pages(["same line", "same line"]) == ["same line", "same line"]


def test_split_text_loses_no_words_and_respects_the_limit():
    words = [f"word{i}" for i in range(1000)]
    pieces = split_text(" ".join(words))
    assert len(pieces) > 1
    assert all(len(piece) <= CHUNK_CHARS for piece in pieces)
    assert set(words) <= set(" ".join(pieces).split())


def test_split_text_handles_text_without_spaces():
    assert all(len(p) <= CHUNK_CHARS for p in split_text("x" * 5000))


def test_page_numbers_survive_skipped_and_repeated_pages():
    intro = "Attention lets a model focus on relevant words."
    later = "Transformers are built from attention layers."
    chunks = make_chunks([intro, "", intro, later], "LLMs", "week1.pdf")
    assert [(c["page"], c["text"]) for c in chunks] == [(1, intro), (4, later)]


def test_chunk_never_crosses_a_page():
    chunks = make_chunks(["alpha " * 300, "beta " * 300], "LLMs", "week1.pdf")
    assert {c["page"] for c in chunks if "alpha" in c["text"]} == {1}
    assert {c["page"] for c in chunks if "beta" in c["text"]} == {2}
