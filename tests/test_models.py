import pytest
from pathlib import Path
import numpy as np
from jwrag.models import DocumentMetadata, Chunk, SynthesisOption, SynthesisResult, Reference


def test_document_metadata_is_frozen() -> None:
    doc = DocumentMetadata(
        id="1", 
        filepath=Path("/tmp/test.txt"), 
        filename="test.txt", 
        file_hash="abc", 
        last_modified=0.0
    )
    with pytest.raises(Exception):  # FrozenInstanceError
        doc.filepath = Path("/tmp/other.txt")


def test_chunk_is_frozen() -> None:
    chunk = Chunk(
        id="1", 
        document_id="doc-1", 
        chunk_index=0, 
        text_content="test", 
        embedding=np.array([0.0], dtype=np.float32), 
        metadata={}
    )
    with pytest.raises(Exception):
        chunk.text_content = "changed"


def test_synthesis_option_is_frozen() -> None:
    opt = SynthesisOption(title="A", reasoning="R", conclusions=["C"])
    with pytest.raises(Exception):
        opt.title = "B"


def test_reference_is_frozen() -> None:
    ref = Reference(filename="doc.pdf", markers={"chapter": "IV", "clause": "3b"})
    with pytest.raises(Exception):
        ref.filename = "other.pdf"


def test_synthesis_result_is_frozen() -> None:
    ref = Reference(filename="doc.pdf", markers={"chapter": "IV", "clause": "3b"})
    res = SynthesisResult(query="Q", options=[], references=[ref])
    with pytest.raises(Exception):
        res.query = "Q2"


def test_document_metadata_binary_precedence() -> None:
    cases = [
        (True, True, 3, "Authority+Recency"),
        (True, False, 2, "Authority"),
        (False, True, 1, "Recency"),
        (False, False, 0, "Standard"),
    ]
    for is_auth, is_rec, expected_tier, expected_label in cases:
        doc = DocumentMetadata(
            id="1",
            filepath=Path("/tmp/doc.pdf"),
            filename="doc.pdf",
            file_hash="h",
            last_modified=0.0,
            is_authoritative=is_auth,
            publication_year=2025 if is_rec else 2015,
            is_recent=is_rec,
        )
        assert doc.precedence_tier == expected_tier
        assert doc.precedence_label == expected_label


def test_conflict_pair_and_triage_report_are_frozen() -> None:
    from jwrag.models import ConflictPair, TriageReport

    conflict = ConflictPair(chunk_a_id="c1", chunk_b_id="c2", tension="Rule A mandates X; Rule B waives X.")
    with pytest.raises(Exception):
        conflict.tension = "changed"

    report = TriageReport(selected_chunks=[], conflicts=[conflict], has_genuine_conflict=True, dropped_duplicate_ids=["c3"])
    with pytest.raises(Exception):
        report.has_genuine_conflict = False

    res = SynthesisResult(query="Q", options=[], references=[], conflicts=[conflict], has_genuine_conflict=True)
    assert res.has_genuine_conflict is True
    assert len(res.conflicts) == 1
