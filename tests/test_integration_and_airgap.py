"""End-to-end integration and strict air-gap isolation tests for JWRAG."""
import socket
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from jwrag.main import JWRAGApp
from jwrag.models import SynthesisOption, SynthesisResult


def test_end_to_end_local_lifecycle_and_airgap(tmp_path: Path, mocker) -> None:
    """Verifies real SQLite + parser + chunker lifecycle and blocks non-localhost sockets."""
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
    mocker.patch("jwrag.main.load_config", return_value=mock_config)

    # Mock only the local Ollama HTTP boundary; keep SQLite, parser, chunker, and TUI real
    mock_engine = MagicMock()
    mock_engine.generate_embedding.side_effect = lambda text: (
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "alpha" in text.lower()
        else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    mock_engine.synthesize.return_value = SynthesisResult(
        query="Compare alpha rules",
        options=[
            SynthesisOption("Conservative", "Follow strict rule.", ["Enforce audit"]),
            SynthesisOption("Adaptive", "Allow phased compliance.", ["Review quarterly"]),
        ],
        references=[],
    )
    mocker.patch("jwrag.main.OllamaSynthesisEngine", return_value=mock_engine)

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
        # Both identical files exist independently in the store
        assert app.store.get_document_by_path(f1.resolve()) is not None
        assert app.store.get_document_by_path(f2.resolve()) is not None

        # Query output preserves markers even in fallback references
        rendered = app.process_query("alpha")
        assert "policy_a.md" in rendered
        assert "Ch. 1" in rendered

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
