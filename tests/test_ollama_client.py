import pytest
from unittest.mock import patch, MagicMock
import numpy as np
from jwrag.models import Chunk
from jwrag.clients import OllamaSynthesisEngine


@pytest.fixture
def engine() -> OllamaSynthesisEngine:
    return OllamaSynthesisEngine(base_url="http://localhost:11434")


def test_generate_embedding_success(engine: OllamaSynthesisEngine) -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
    mock_response.raise_for_status = MagicMock()
    
    with patch.object(engine.client, 'post', return_value=mock_response) as mock_post:
        result = engine.generate_embedding("Test text")
        
        assert isinstance(result, np.ndarray)
        assert np.allclose(result, [0.1, 0.2, 0.3])
        mock_post.assert_called_once()


def test_generate_embedding_failure(engine: OllamaSynthesisEngine) -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = Exception("Network Error")
    
    with patch.object(engine.client, 'post', return_value=mock_response):
        with pytest.raises(Exception):
            engine.generate_embedding("Test text")


def test_synthesize_success(engine: OllamaSynthesisEngine) -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"response": '{"options": [{"title": "A", "reasoning": "R", "conclusions": ["C1"]}], "references": [{"filename": "doc1.pdf", "markers": {"chapter": "5", "clause": "2"}}]}'}
    mock_response.raise_for_status = MagicMock()
    
    with patch.object(engine.client, 'post', return_value=mock_response) as mock_post:
        chunks = [Chunk(id="1", document_id="d1", chunk_index=0, text_content="Context A", embedding=np.zeros(3), metadata={"filename": "doc1.pdf", "markers": {"chapter": "5", "clause": "2"}})]
        result = engine.synthesize("Query?", chunks)
        
        assert len(result.options) == 1
        assert result.options[0].title == "A"
        assert len(result.references) == 1
        assert result.references[0].filename == "doc1.pdf"
        assert result.references[0].markers["chapter"] == "5"
        assert result.references[0].markers["clause"] == "2"
        
        # Verify prompt prefixing
        call_args = mock_post.call_args[1]["json"]
        assert "[Document: doc1.pdf, Markers: {'chapter': '5', 'clause': '2'}]" in call_args["prompt"]


def test_synthesize_json_parsing_fallbacks(engine: OllamaSynthesisEngine) -> None:
    # Test markdown fence stripping
    mock_response = MagicMock()
    mock_response.json.return_value = {"response": '```json\n{"options": [{"title": "B", "reasoning": "R", "conclusions": []}], "references": []}\n```'}
    mock_response.raise_for_status = MagicMock()
    
    with patch.object(engine.client, 'post', return_value=mock_response):
        chunks = [Chunk(id="1", document_id="d1", chunk_index=0, text_content="Context B", embedding=np.zeros(3), metadata={})]
        result = engine.synthesize("Query?", chunks)
        assert len(result.options) == 1
        assert result.options[0].title == "B"

    # Test regex extraction
    mock_response2 = MagicMock()
    mock_response2.json.return_value = {"response": "Some text before {\"options\": [{\"title\": \"C\", \"reasoning\": \"R\", \"conclusions\": []}], \"references\": []} after text"}
    mock_response2.raise_for_status = MagicMock()
    
    with patch.object(engine.client, 'post', return_value=mock_response2):
        chunks = [Chunk(id="1", document_id="d1", chunk_index=0, text_content="Context C", embedding=np.zeros(3), metadata={})]
        result = engine.synthesize("Query?", chunks)
        assert len(result.options) == 1
        assert result.options[0].title == "C"


def test_synthesize_hard_fallback_on_max_retries(engine: OllamaSynthesisEngine) -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"response": "Invalid JSON {{{"}
    mock_response.raise_for_status = MagicMock()
    
    call_count = 0
    def side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return mock_response
        
    with patch.object(engine.client, 'post', side_effect=side_effect):
        chunks = [Chunk(id="1", document_id="d1", chunk_index=0, text_content="Context D", embedding=np.zeros(3), metadata={})]
        result = engine.synthesize("Query?", chunks)
        
        assert call_count == 3 # 1 initial + 2 retries
        assert len(result.options) == 1
        assert result.options[0].title == "Parsing Failure"


def test_synthesize_retry_escalates_prompt_and_filters_hallucinated_refs(engine: OllamaSynthesisEngine) -> None:
    bad_resp = MagicMock()
    bad_resp.json.return_value = {"response": "Not JSON at all"}
    bad_resp.raise_for_status = MagicMock()

    good_resp = MagicMock()
    good_resp.json.return_value = {
        "response": (
            '{"options": [{"title": "Opt A", "reasoning": "R1", "conclusions": ["C1"]},'
            ' {"title": "Opt B", "reasoning": "R2", "conclusions": ["C2"]}],'
            ' "references": ['
            '   {"filename": "real.pdf", "markers": {"page": "5"}},'
            '   {"filename": "hallucinated.pdf", "markers": {"page": "99"}}'
            ' ]}'
        )
    }
    good_resp.raise_for_status = MagicMock()

    with patch.object(engine.client, "post", side_effect=[bad_resp, good_resp]) as mock_post:
        chunks = [
            Chunk(
                id="1",
                document_id="d1",
                chunk_index=0,
                text_content="Real content",
                embedding=np.zeros(3, dtype=np.float32),
                metadata={"filename": "real.pdf", "markers": {"page": "5"}},
            )
        ]
        result = engine.synthesize("Query?", chunks)

        assert mock_post.call_count == 2
        retry_prompt = mock_post.call_args_list[1][1]["json"]["prompt"]
        assert "CRITICAL: Output ONLY raw JSON" in retry_prompt
        assert len(result.references) == 1
        assert result.references[0].filename == "real.pdf"


def test_check_health_hits_tags_endpoint(engine: OllamaSynthesisEngine) -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    with patch.object(engine.client, "get", return_value=mock_resp) as mock_get:
        assert engine.check_health() is True
        mock_get.assert_called_once_with("http://localhost:11434/api/tags")


def test_synthesize_includes_precedence_and_triage_conflicts(engine: OllamaSynthesisEngine) -> None:
    from jwrag.models import ConflictPair, TriageReport

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "response": (
            '{"options": ['
            '  {"title": "Follow Statute", "reasoning": "Binding rule.", "conclusions": ["Retain 7 years"]},'
            '  {"title": "Seek Waiver", "reasoning": "Pilot exception.", "conclusions": ["Apply for exemption"]}'
            '], "references": [{"filename": "statute.pdf", "markers": {"page": "2"}}]}'
        )
    }

    c1 = Chunk(
        id="c1",
        document_id="d1",
        chunk_index=0,
        text_content="Must retain for 7 years.",
        embedding=np.zeros(3, dtype=np.float32),
        metadata={"filename": "statute.pdf", "markers": {"page": "2"}, "precedence_label": "Authority+Recency"},
    )
    c2 = Chunk(
        id="c2",
        document_id="d2",
        chunk_index=0,
        text_content="Pilot allows 1-year purge.",
        embedding=np.zeros(3, dtype=np.float32),
        metadata={"filename": "memo.pdf", "markers": {"page": "1"}, "precedence_label": "Standard"},
    )
    conflict = ConflictPair(chunk_a_id="c1", chunk_b_id="c2", tension="7-year mandate vs 1-year pilot purge")
    triage = TriageReport(selected_chunks=[c1, c2], conflicts=[conflict], has_genuine_conflict=True)

    with patch.object(engine.client, "post", return_value=mock_resp) as mock_post:
        result = engine.synthesize("Retention period?", [c1, c2], triage_report=triage)

    sent_prompt = mock_post.call_args[1]["json"]["prompt"]
    assert "Precedence: Authority+Recency" in sent_prompt
    assert "DETECTED CONFLICTS" in sent_prompt
    assert "7-year mandate vs 1-year pilot purge" in sent_prompt
    assert result.has_genuine_conflict is True
    assert result.conflicts == [conflict]
