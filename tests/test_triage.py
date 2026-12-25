from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from jwrag.interfaces import ITriageEngine
from jwrag.models import Chunk
from jwrag.triage import CloudTriageEngine, OllamaTriageEngine


def _chunk(cid: str, doc_id: str, text: str, label: str = "Standard") -> Chunk:
    return Chunk(
        id=cid,
        document_id=doc_id,
        chunk_index=0,
        text_content=text,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        metadata={"filename": f"{doc_id}.pdf", "markers": {"page": "1"}, "precedence_label": label},
    )


def test_ollama_triage_engine_implements_interface_and_default_model() -> None:
    engine = OllamaTriageEngine()
    assert isinstance(engine, ITriageEngine)
    assert engine.triage_model == "strands-decider:2b-mlx-bf16"
    engine.close()


def test_classify_document_extracts_authority_and_recency() -> None:
    engine = OllamaTriageEngine()
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"response": '{"is_authoritative": true, "publication_year": 2025}'}

    with patch.object(engine.client, "post", return_value=mock_resp):
        is_auth, pub_year, is_rec = engine.classify_document(
            "national_guideline_2025.pdf",
            "Official National Clinical Standard. Published 2025.",
            current_year=2026,
            recency_years=3,
        )
        assert is_auth is True
        assert pub_year == 2025
        assert is_rec is True

    # Old authoritative document -> is_recent is False
    mock_resp.json.return_value = {"response": '{"is_authoritative": true, "publication_year": 2018}'}
    with patch.object(engine.client, "post", return_value=mock_resp):
        is_auth, pub_year, is_rec = engine.classify_document(
            "statute_2018.pdf", "Statutory Code 2018", current_year=2026, recency_years=3
        )
        assert is_auth is True
        assert pub_year == 2018
        assert is_rec is False

    # Graceful fallback on malformed JSON
    mock_resp.json.return_value = {"response": "not valid json"}
    with patch.object(engine.client, "post", return_value=mock_resp):
        assert engine.classify_document("x.txt", "text", current_year=2026) == (False, None, False)

    engine.close()


def test_filter_relevant_chunks_batches_and_ranks_high_before_medium() -> None:
    engine = OllamaTriageEngine()
    chunks = [_chunk(f"c{i}", f"d{i}", f"Content about topic {i}") for i in range(12)]

    batch_responses = [
        {"response": '{"high": ["c2"], "medium": ["c0"], "drop": ["c1", "c3", "c4"]}'},
        {"response": '{"high": ["c7"], "medium": ["c5", "c6"], "drop": ["c8", "c9"]}'},
        {"response": '{"high": ["c11"], "medium": [], "drop": ["c10"]}'},
    ]

    def fake_post(*args, **kwargs):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = batch_responses.pop(0)
        return resp

    with patch.object(engine.client, "post", side_effect=fake_post) as mock_post:
        kept = engine.filter_relevant_chunks("topic query", chunks, batch_size=5, max_keep=4)

    assert mock_post.call_count == 3
    # High-relevance chunks come first, followed by medium, capped at max_keep=4
    assert [c.id for c in kept] == ["c2", "c7", "c11", "c0"]
    engine.close()


def test_detect_conflicts_returns_grounded_conflicts_and_drops_duplicates() -> None:
    engine = OllamaTriageEngine()
    chunks = [
        _chunk("c1", "statute", "Data must be retained for 7 years.", "Authority+Recency"),
        _chunk("c2", "memo", "Data may be purged after 1 year for pilot trials.", "Standard"),
        _chunk("c3", "copy", "Data must be retained for 7 years (duplicate quote).", "Standard"),
    ]

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "response": (
            '{"has_genuine_conflict": true, '
            '"conflicts": ['
            '  {"chunk_a_id": "c1", "chunk_b_id": "c2", "tension": "7-year mandatory retention vs 1-year pilot purge"},'
            '  {"chunk_a_id": "c1", "chunk_b_id": "hallucinated_99", "tension": "Invalid ID"}'
            '], '
            '"duplicate_ids": ["c3"]}'
        )
    }

    with patch.object(engine.client, "post", return_value=mock_resp):
        report = engine.detect_conflicts("How long must data be retained?", chunks)

    assert report.has_genuine_conflict is True
    assert [c.id for c in report.selected_chunks] == ["c1", "c2"]
    assert report.dropped_duplicate_ids == ["c3"]
    assert len(report.conflicts) == 1
    assert report.conflicts[0].chunk_a_id == "c1"
    assert report.conflicts[0].chunk_b_id == "c2"
    engine.close()


def test_cloud_triage_engine_sanitizes_and_deanonymizes_conflicts() -> None:
    engine = CloudTriageEngine(api_key="sk-test")
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"has_genuine_conflict": true, '
        '"conflicts": [{"chunk_a_id": "c1", "chunk_b_id": "c2", "tension": "<PERSON_1> mandated X while <PERSON_2> waived X"}], '
        '"duplicate_ids": []}'
    )
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
    engine.client = mock_client

    chunks = [
        _chunk("c1", "d1", "Alice Johnson mandated strict review."),
        _chunk("c2", "d2", "Bob Smith waived review for emergencies."),
    ]
    report = engine.detect_conflicts("Should review be required?", chunks)

    sent_prompt = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
    assert "Alice Johnson" not in sent_prompt
    assert "Bob Smith" not in sent_prompt

    assert report.has_genuine_conflict is True
    assert len(report.conflicts) == 1
    assert "Alice Johnson" in report.conflicts[0].tension
    assert "Bob Smith" in report.conflicts[0].tension
