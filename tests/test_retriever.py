from pathlib import Path
import numpy as np

from jwrag.models import Chunk, DocumentMetadata
from jwrag.retriever import JudgmentRetriever


def _make_chunk(doc_id: str, idx: int, text: str = "body") -> Chunk:
    return Chunk(
        id=f"{doc_id}_{idx}",
        document_id=doc_id,
        chunk_index=idx,
        text_content=text,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        metadata={"filename": f"{doc_id}.pdf", "markers": {"page": str(idx + 1)}},
    )


def _make_doc(doc_id: str, is_auth: bool = False, is_rec: bool = False, year: int | None = None) -> DocumentMetadata:
    return DocumentMetadata(
        id=doc_id,
        filepath=Path(f"/tmp/{doc_id}.pdf"),
        filename=f"{doc_id}.pdf",
        file_hash=f"h_{doc_id}",
        last_modified=1.0,
        is_authoritative=is_auth,
        publication_year=year,
        is_recent=is_rec,
    )


def test_collapse_neighbor_chunks_drops_adjacent_same_doc_and_caps_per_doc() -> None:
    chunks = [
        _make_chunk("docA", 10),
        _make_chunk("docA", 11),  # adjacent to 10 -> drop
        _make_chunk("docA", 9),   # adjacent to 10 -> drop
        _make_chunk("docB", 10),  # different doc -> keep
        _make_chunk("docA", 15),  # non-adjacent -> keep
        _make_chunk("docA", 20),  # non-adjacent -> keep
        _make_chunk("docA", 25),  # exceeds max_per_doc=3 -> drop
    ]
    pruned = JudgmentRetriever.collapse_neighbor_chunks(chunks, max_per_doc=3)
    ids = [c.id for c in pruned]
    assert ids == ["docA_10", "docB_10", "docA_15", "docA_20"]


def test_balance_and_tag_precedence_balances_docs_and_tags_binary_tiers() -> None:
    chunks = [
        _make_chunk("memo_old", 0),
        _make_chunk("memo_old", 5),
        _make_chunk("memo_old", 10),
        _make_chunk("memo_recent", 0),
        _make_chunk("statute_old", 0),
        _make_chunk("statute_new", 0),
    ]
    docs = {
        "memo_old": _make_doc("memo_old", is_auth=False, is_rec=False, year=2018),
        "memo_recent": _make_doc("memo_recent", is_auth=False, is_rec=True, year=2025),
        "statute_old": _make_doc("statute_old", is_auth=True, is_rec=False, year=2016),
        "statute_new": _make_doc("statute_new", is_auth=True, is_rec=True, year=2026),
    }

    balanced = JudgmentRetriever.balance_and_tag_precedence(
        chunks, docs, max_per_doc=2, max_total=5
    )

    # All 4 distinct docs must be represented; memo_old capped at 2
    assert len(balanced) == 5
    doc_ids = [c.document_id for c in balanced]
    assert set(doc_ids) == {"memo_old", "memo_recent", "statute_old", "statute_new"}
    assert doc_ids.count("memo_old") == 2

    # Highest binary precedence tier comes first (Authority+Recency > Authority > Recency > Standard)
    tiers = [c.metadata["precedence_tier"] for c in balanced]
    assert tiers[0] == 3
    assert balanced[0].metadata["precedence_label"] == "Authority+Recency"
    assert balanced[1].metadata["precedence_label"] == "Authority"
    assert balanced[2].metadata["precedence_label"] == "Recency"
    assert balanced[3].metadata["precedence_label"] == "Standard"

    # Original input chunk metadata was not mutated
    assert "precedence_tier" not in chunks[0].metadata


def test_balance_backfills_when_single_document_corpus() -> None:
    chunks = [_make_chunk("only_doc", i * 3) for i in range(5)]
    docs = {"only_doc": _make_doc("only_doc", is_auth=True, is_rec=True, year=2025)}

    balanced = JudgmentRetriever.balance_and_tag_precedence(
        chunks, docs, max_per_doc=2, max_total=4
    )
    # Even though max_per_doc=2, single-doc corpus backfills up to max_total=4 so LLM has context
    assert len(balanced) == 4
