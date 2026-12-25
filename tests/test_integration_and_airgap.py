"""End-to-end integration and strict air-gap isolation tests for JWRAG."""
import socket
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from jwrag.main import JWRAGApp
from jwrag.models import ConflictPair, SynthesisOption, SynthesisResult, TriageReport


def test_end_to_end_local_lifecycle_and_airgap(tmp_path: Path, mocker) -> None:
    """Verifies real SQLite + parser + chunker + dual-process lifecycle and blocks non-localhost sockets."""
    real_create_connection = socket.create_connection

    def guarded_create_connection(address, *args, **kwargs):
        host = address[0]
        if host not in ("localhost", "127.0.0.1", "::1"):
            raise RuntimeError(f"Air-gap violation: attempted connection to {host}")
        return real_create_connection(address, *args, **kwargs)

    mocker.patch("socket.create_connection", side_effect=guarded_create_connection)

    mock_config = MagicMock()
    mock_config.engine_type = "local"
    mock_config.base_url = "http://localhost:11434"
    mock_config.embedding_model = "qwen3-embedding:4b"
    mock_config.synthesis_model = "gemma4:26b-mlx"
    mock_config.triage_model = "strands-decider:2b-mlx-bf16"
    mock_config.recency_years = 3
    mocker.patch("jwrag.main.load_config", return_value=mock_config)

    # Mock only the local Ollama HTTP boundaries; keep SQLite, parser, chunker, retriever, and TUI real
    mock_engine = MagicMock()
    mock_engine.generate_embedding.side_effect = lambda text: (
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "alpha" in text.lower()
        else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    mock_engine.synthesize.side_effect = lambda q, chunks, triage_report=None: SynthesisResult(
        query=q,
        options=[
            SynthesisOption("Conservative", "Follow strict rule.", ["Enforce audit"]),
            SynthesisOption("Adaptive", "Allow phased compliance.", ["Review quarterly"]),
        ],
        references=[],
        conflicts=list(triage_report.conflicts) if triage_report else [],
        has_genuine_conflict=triage_report.has_genuine_conflict if triage_report else None,
    )
    mocker.patch("jwrag.main.OllamaSynthesisEngine", return_value=mock_engine)

    mock_triage = MagicMock()
    mock_triage.classify_document.side_effect = lambda fname, fm, current_year, recency_years=3: (
        (True, 2026, True) if "policy_a" in fname else (False, 2019, False)
    )
    mock_triage.filter_relevant_chunks.side_effect = lambda q, chunks, **kwargs: chunks
    mock_triage.detect_conflicts.side_effect = lambda q, chunks: TriageReport(
        selected_chunks=chunks,
        conflicts=[
            ConflictPair(
                chunk_a_id=chunks[0].id,
                chunk_b_id=chunks[-1].id,
                tension="Authoritative policy_a vs informal policy_b",
            )
        ] if len(chunks) >= 2 else [],
        has_genuine_conflict=len(chunks) >= 2,
    )
    mocker.patch("jwrag.main.OllamaTriageEngine", return_value=mock_triage)

    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    # Two files with IDENTICAL content must NOT collide on primary key!
    f1 = doc_dir / "policy_a.md"
    f2 = doc_dir / "policy_b.md"
    f1.write_text("# Chapter 1\n\n1. Alpha protocol rule one.\n\n2. Alpha protocol rule two.")
    f2.write_text("# Chapter 1\n\n1. Alpha protocol rule one.\n\n2. Alpha protocol rule two.")

    db_path = tmp_path / "jwrag.db"
    app = JWRAGApp(db_path, doc_dir)
    try:
        # Both identical files exist independently with classified binary precedence
        doc1 = app.store.get_document_by_path(f1.resolve())
        doc2 = app.store.get_document_by_path(f2.resolve())
        assert doc1 is not None and doc1.precedence_label == "Authority+Recency"
        assert doc2 is not None and doc2.precedence_label == "Standard"

        # Query output includes conflict block and preserves markers in fallback references
        rendered = app.process_query("alpha")
        assert "--- Conflicts & Tensions ---" in rendered
        assert "Authoritative policy_a vs informal policy_b" in rendered
        assert "policy_a.md" in rendered
        assert "Ch. 1" in rendered

        # Verify System-2 received precedence-tagged chunks ordered Authority+Recency first
        passed_chunks = mock_engine.synthesize.call_args[0][1]
        assert passed_chunks[0].metadata["precedence_label"] == "Authority+Recency"

        # Modify f1 and ensure no stale chunks remain
        f1.write_text("# Chapter 2\n\n1. Beta updated rule.")
        app.ingester.ingest_file(f1.resolve())
        chunks_alpha = app.store.search_similar_chunks(
            np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=10, min_similarity=0.5
        )
        assert all(c.metadata.get("filename") != "policy_a.md" for c in chunks_alpha)
        chunks_all = app.store.search_similar_chunks(np.array([0.0, 1.0, 0.0], dtype=np.float32), top_k=10)
        assert any("Beta updated rule" in c.text_content for c in chunks_all)
        assert all("Alpha" not in c.text_content for c in chunks_all if c.metadata.get("filename") == "policy_a.md")

        # Delete f2 and verify zero leaked chunks remain searchable
        f2.unlink()
        app.ingester.delete_file(f2.resolve())
        chunks_after_delete = app.store.search_similar_chunks(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=10)
        assert all(c.metadata.get("filename") != "policy_b.md" for c in chunks_after_delete)
    finally:
        app.stop()
