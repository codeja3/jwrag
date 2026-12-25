import pytest
from unittest.mock import patch, MagicMock
import numpy as np
from jwrag.cloud_client import CloudSynthesisEngine
from jwrag.models import Chunk, SynthesisResult

@pytest.fixture
def engine() -> CloudSynthesisEngine:
    return CloudSynthesisEngine(
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        embedding_model="text-embedding-3-small",
        synthesis_model="gpt-6.2-sol"
    )

def test_cloud_generate_embedding(engine: CloudSynthesisEngine) -> None:
    with patch("jwrag.cloud_client.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
        mock_client.embeddings.create.return_value = mock_response
        MockOpenAI.return_value = mock_client
        
        # Override the engine client with mock
        engine.client = mock_client
        
        # Mock the sanitizer to return the text and an empty mapping
        with patch.object(engine.sanitizer, "anonymize", return_value=("Anon text", {})):
            vec = engine.generate_embedding("Test text")
            
            assert vec.shape == (3,)
            assert np.allclose(vec, np.array([0.1, 0.2, 0.3]))
            mock_client.embeddings.create.assert_called_once_with(
                input="Anon text",
                model="text-embedding-3-small"
            )

def test_cloud_synthesize(engine: CloudSynthesisEngine) -> None:
    with patch("jwrag.cloud_client.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_choice = MagicMock()
        
        # The mocked LLM returns anonymized JSON
        mock_choice.message.content = '''
        {
            "options": [
                {
                    "title": "Option for <PERSON_1>",
                    "reasoning": "Because <PERSON_1> is good.",
                    "conclusions": ["Contact <PERSON_1>"]
                }
            ]
        }
        '''
        mock_response = MagicMock(choices=[mock_choice])
        mock_client.chat.completions.create.return_value = mock_response
        
        # Override the engine client with mock
        engine.client = mock_client
        
        chunks = [Chunk(id="1", document_id="d1", chunk_index=0, text_content="John Doe context", embedding=np.zeros(3), metadata={})]
        
        # Mock the sanitizer to simulate anonymization
        mapping = {"<PERSON_1>": "John Doe"}
        def mock_anonymize(text: str) -> tuple[str, dict[str, str]]:
            return text.replace("John Doe", "<PERSON_1>"), mapping
            
        def mock_deanonymize(text: str, m: dict[str, str]) -> str:
            return text.replace("<PERSON_1>", "John Doe")
            
        with patch.object(engine.sanitizer, "anonymize", side_effect=mock_anonymize):
            with patch.object(engine.sanitizer, "deanonymize", side_effect=mock_deanonymize):
                result = engine.synthesize("What about John Doe?", chunks)
                
                assert len(result.options) == 1
                assert result.options[0].title == "Option for John Doe"
                assert result.options[0].reasoning == "Because John Doe is good."
                assert result.options[0].conclusions[0] == "Contact John Doe"


def test_cloud_synthesize_citation_parity_and_no_pii_collision(engine: CloudSynthesisEngine) -> None:
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = '''
    {
        "options": [
            {
                "title": "Conservative view for <PERSON_1>",
                "reasoning": "<PERSON_1> and <PERSON_2> both signed off.",
                "conclusions": ["Audit <PERSON_1>"]
            },
            {
                "title": "Progressive view",
                "reasoning": "Streamline review for <PERSON_2>.",
                "conclusions": ["Delegate to <PERSON_2>"]
            }
        ],
        "references": [
            {
                "filename": "policy.pdf",
                "markers": {"chapter": "3", "page": "12", "paragraph": "4"}
            }
        ]
    }
    '''
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
    engine.client = mock_client

    chunks = [
        Chunk(
            id="1",
            document_id="d1",
            chunk_index=0,
            text_content="Alice Johnson authorized the release.",
            embedding=np.zeros(3, dtype=np.float32),
            metadata={"filename": "policy.pdf", "markers": {"chapter": "3", "page": "12", "paragraph": "4"}},
        )
    ]

    result = engine.synthesize("Should Bob Smith approve this?", chunks)

    # Verify prompt includes document & marker prefixes
    sent_prompt = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
    assert "[Document: policy.pdf, Markers: {'chapter': '3', 'page': '12', 'paragraph': '4'}]" in sent_prompt
    assert '"references"' in sent_prompt

    # Verify references are parsed and preserved
    assert len(result.references) == 1
    assert result.references[0].filename == "policy.pdf"
    assert result.references[0].markers["chapter"] == "3"
    assert result.references[0].markers["page"] == "12"
    assert result.references[0].markers["paragraph"] == "4"

    # Verify both Alice Johnson and Bob Smith survive without placeholder collision
    combined_text = " ".join(o.title + " " + o.reasoning for o in result.options)
    assert "Alice Johnson" in combined_text
    assert "Bob Smith" in combined_text


def test_cloud_synthesize_sanitizes_triage_conflicts(engine: CloudSynthesisEngine) -> None:
    from jwrag.models import ConflictPair, TriageReport

    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"options": ['
        '  {"title": "Enforce", "reasoning": "<PERSON_1> rule governs.", "conclusions": ["Comply"]},'
        '  {"title": "Waive", "reasoning": "<PERSON_2> memo permits exception.", "conclusions": ["Request waiver"]}'
        '], "references": [{"filename": "statute.pdf", "markers": {"page": "1"}}]}'
    )
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
    engine.client = mock_client

    c1 = Chunk(
        id="c1",
        document_id="d1",
        chunk_index=0,
        text_content="Alice Johnson issued a binding audit mandate.",
        embedding=np.zeros(3, dtype=np.float32),
        metadata={"filename": "statute.pdf", "markers": {"page": "1"}, "precedence_label": "Authority"},
    )
    conflict = ConflictPair(
        chunk_a_id="c1",
        chunk_b_id="c2",
        tension="Alice Johnson mandated audit while Bob Smith proposed waiver",
    )
    triage = TriageReport(selected_chunks=[c1], conflicts=[conflict], has_genuine_conflict=True)

    result = engine.synthesize("Audit required?", [c1], triage_report=triage)

    sent_prompt = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
    assert "Alice Johnson" not in sent_prompt
    assert "Bob Smith" not in sent_prompt
    assert "DETECTED CONFLICTS" in sent_prompt
    assert result.conflicts == [conflict]
    assert result.has_genuine_conflict is True
