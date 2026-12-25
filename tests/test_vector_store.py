import pytest
import numpy as np
from pathlib import Path
from jwrag.models import DocumentMetadata, Chunk
from jwrag.vector_store import SQLiteVectorStore


@pytest.fixture
def db_path(temp_dir: Path) -> Path:
    return temp_dir / "test_jwrag.db"


@pytest.fixture
def store(db_path: Path) -> SQLiteVectorStore:
    s = SQLiteVectorStore(db_path)
    s.initialize()
    return s


def test_initialize_creates_tables(store: SQLiteVectorStore, db_path: Path) -> None:
    assert db_path.exists()


def test_upsert_and_retrieve_document(store: SQLiteVectorStore, temp_dir: Path) -> None:
    doc = DocumentMetadata(
        id="doc-1",
        filepath=temp_dir / "test.txt",
        filename="test.txt",
        file_hash="abc123",
        last_modified=1234567890.0
     )
    chunk = Chunk(
        id="chunk-1",
        document_id="doc-1",
        chunk_index=0,
        text_content="Hello world",
        embedding=np.array([0.1, 0.2, 0.3], dtype=np.float32),
        metadata={"page": 1}
     )
    store.upsert_document(doc, [chunk])
    
    retrieved = store.get_document_by_path(temp_dir / "test.txt")
    assert retrieved is not None
    assert retrieved.id == "doc-1"


def test_search_similar_chunks_ranking(store: SQLiteVectorStore) -> None:
    doc = DocumentMetadata(
        id="doc-1",
        filepath=Path("/tmp/test.txt"),
        filename="test.txt",
        file_hash="abc123",
        last_modified=1234567890.0
     )
    # Vector A: [1.0, 0.0, 0.0]
    vec1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Vector B: [0.0, 1.0, 0.0]
    vec2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    
    chunk1 = Chunk(id="c1", document_id="doc-1", chunk_index=0, text_content="A", embedding=vec1, metadata={})
    chunk2 = Chunk(id="c2", document_id="doc-1", chunk_index=1, text_content="B", embedding=vec2, metadata={})
    
    store.upsert_document(doc, [chunk1, chunk2])
    
    # Query vector closer to A: [0.9, 0.1, 0.0]
    query_vec = np.array([0.9, 0.1, 0.0], dtype=np.float32)
    results = store.search_similar_chunks(query_vec, top_k=2)
    
    assert len(results) == 2
    # A should be ranked higher than B due to cosine similarity
    assert results[0].text_content == "A"
    assert results[1].text_content == "B"


def test_delete_document(store: SQLiteVectorStore, temp_dir: Path) -> None:
    doc = DocumentMetadata(
        id="doc-1",
        filepath=temp_dir / "test.txt",
        filename="test.txt",
        file_hash="abc123",
        last_modified=1234567890.0
     )
    chunk = Chunk(id="c1", document_id="doc-1", chunk_index=0, text_content="A", embedding=np.array([1.0], dtype=np.float32), metadata={})
    store.upsert_document(doc, [chunk])
    
    store.delete_document(temp_dir / "test.txt")
    
    retrieved = store.get_document_by_path(temp_dir / "test.txt")
    assert retrieved is None


def test_delete_document_removes_chunks_from_search(store: SQLiteVectorStore, temp_dir: Path) -> None:
    filepath = temp_dir / "secret.txt"
    doc = DocumentMetadata(
        id="doc-secret",
        filepath=filepath,
        filename="secret.txt",
        file_hash="hash-secret",
        last_modified=1234567890.0,
    )
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    chunk = Chunk(id="c-secret", document_id="doc-secret", chunk_index=0, text_content="Confidential", embedding=vec, metadata={"filename": "secret.txt"})
    store.upsert_document(doc, [chunk])

    store.delete_document(filepath)

    results = store.search_similar_chunks(vec, top_k=5)
    assert results == []


def test_upsert_same_filepath_new_id_purges_old_chunks(store: SQLiteVectorStore, temp_dir: Path) -> None:
    filepath = temp_dir / "policy.txt"
    vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    doc_v1 = DocumentMetadata(id="old-id", filepath=filepath, filename="policy.txt", file_hash="h1", last_modified=1.0)
    store.upsert_document(doc_v1, [Chunk(id="old-id_0", document_id="old-id", chunk_index=0, text_content="Old Version", embedding=vec, metadata={})])

    doc_v2 = DocumentMetadata(id="new-id", filepath=filepath, filename="policy.txt", file_hash="h2", last_modified=2.0)
    store.upsert_document(doc_v2, [Chunk(id="new-id_0", document_id="new-id", chunk_index=0, text_content="New Version", embedding=vec, metadata={})])

    results = store.search_similar_chunks(vec, top_k=5)
    assert len(results) == 1
    assert results[0].text_content == "New Version"


def test_search_skips_dimension_mismatch_gracefully(store: SQLiteVectorStore, temp_dir: Path) -> None:
    doc3 = DocumentMetadata(id="d3", filepath=temp_dir / "d3.txt", filename="d3.txt", file_hash="h3", last_modified=1.0)
    doc4 = DocumentMetadata(id="d4", filepath=temp_dir / "d4.txt", filename="d4.txt", file_hash="h4", last_modified=1.0)

    store.upsert_document(doc3, [Chunk(id="d3_0", document_id="d3", chunk_index=0, text_content="3D match", embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32), metadata={})])
    store.upsert_document(doc4, [Chunk(id="d4_0", document_id="d4", chunk_index=0, text_content="4D mismatch", embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), metadata={})])

    results = store.search_similar_chunks(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=5)
    assert len(results) == 1
    assert results[0].text_content == "3D match"


def test_search_respects_min_similarity_and_max_per_document(store: SQLiteVectorStore, temp_dir: Path) -> None:
    doc_a = DocumentMetadata(id="da", filepath=temp_dir / "a.txt", filename="a.txt", file_hash="ha", last_modified=1.0)
    doc_b = DocumentMetadata(id="db", filepath=temp_dir / "b.txt", filename="b.txt", file_hash="hb", last_modified=1.0)

    store.upsert_document(doc_a, [
        Chunk(id="da_0", document_id="da", chunk_index=0, text_content="A1", embedding=np.array([1.0, 0.0], dtype=np.float32), metadata={}),
        Chunk(id="da_1", document_id="da", chunk_index=1, text_content="A2", embedding=np.array([0.99, 0.01], dtype=np.float32), metadata={}),
        Chunk(id="da_2", document_id="da", chunk_index=2, text_content="A3", embedding=np.array([0.98, 0.02], dtype=np.float32), metadata={}),
    ])
    store.upsert_document(doc_b, [
        Chunk(id="db_0", document_id="db", chunk_index=0, text_content="B1", embedding=np.array([0.8, 0.6], dtype=np.float32), metadata={}),
        Chunk(id="db_1", document_id="db", chunk_index=1, text_content="B_low", embedding=np.array([0.0, 1.0], dtype=np.float32), metadata={}),
    ])

    results = store.search_similar_chunks(
        np.array([1.0, 0.0], dtype=np.float32),
        top_k=3,
        min_similarity=0.5,
        max_per_document=2,
    )
    texts = [r.text_content for r in results]
    assert texts == ["A1", "A2", "B1"]


def test_list_and_migrate_document_paths(store: SQLiteVectorStore, temp_dir: Path) -> None:
    rel_path = Path("relative_doc.txt")
    doc = DocumentMetadata(id="drel", filepath=rel_path, filename="relative_doc.txt", file_hash="hrel", last_modified=1.0)
    store.upsert_document(doc, [])

    assert rel_path in store.list_document_paths()
    migrated = store.migrate_relative_paths()
    assert migrated == 1
    paths = store.list_document_paths()
    assert all(p.is_absolute() for p in paths)


def test_upsert_persists_precedence_metadata_and_bulk_lookup(store: SQLiteVectorStore, temp_dir: Path) -> None:
    doc = DocumentMetadata(
        id="doc-auth",
        filepath=temp_dir / "statute.pdf",
        filename="statute.pdf",
        file_hash="h-auth",
        last_modified=100.0,
        is_authoritative=True,
        publication_year=2025,
        is_recent=True,
    )
    store.upsert_document(doc, [])

    retrieved = store.get_document_by_path(temp_dir / "statute.pdf")
    assert retrieved is not None
    assert retrieved.is_authoritative is True
    assert retrieved.publication_year == 2025
    assert retrieved.is_recent is True
    assert retrieved.precedence_tier == 3

    bulk = store.get_documents_by_ids(["doc-auth"])
    assert "doc-auth" in bulk
    assert bulk["doc-auth"].precedence_label == "Authority+Recency"


def test_initialize_migrates_legacy_documents_table(temp_dir: Path) -> None:
    import sqlite3

    legacy_db = temp_dir / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute("""
        CREATE TABLE documents (
            id TEXT PRIMARY KEY,
            filepath TEXT UNIQUE NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            last_modified REAL NOT NULL,
            indexed_at REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

    store = SQLiteVectorStore(legacy_db)
    store.initialize()

    doc = DocumentMetadata(
        id="d-mig",
        filepath=temp_dir / "new.pdf",
        filename="new.pdf",
        file_hash="hmig",
        last_modified=1.0,
        is_authoritative=True,
        publication_year=2026,
        is_recent=True,
    )
    store.upsert_document(doc, [])
    loaded = store.get_document_by_path(temp_dir / "new.pdf")
    assert loaded is not None
    assert loaded.is_authoritative is True
    assert loaded.publication_year == 2026
