import json
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from jwrag.interfaces import IVectorStore
from jwrag.models import Chunk, DocumentMetadata


class SQLiteVectorStore(IVectorStore):
    """SQLite-backed vector store implementation adhering to IVectorStore interface."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._local = threading.local()
        self._cache_lock = threading.Lock()
        self._mutation_gen = 0
        self._cached_gen = -1
        self._cached_data_version: Optional[int] = None
        self._matrix_by_dim: Dict[int, Tuple[np.ndarray, List[str], List[str]]] = {}

    def _get_connection(self) -> sqlite3.Connection:
        """Retrieves or initializes a configured SQLite connection for the current thread."""
        if not hasattr(self._local, "conn"):
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA busy_timeout = 5000")
            self._local.conn = conn
        return self._local.conn

    def _invalidate_cache(self) -> None:
        """Marks the in-memory vector matrix cache as stale."""
        with self._cache_lock:
            self._mutation_gen += 1
            self._matrix_by_dim.clear()

    def _get_data_version(self, conn: sqlite3.Connection) -> int:
        """Returns SQLite's data_version to detect cross-connection mutations."""
        row = conn.execute("PRAGMA data_version").fetchone()
        return int(row[0]) if row is not None else 0

    def _ensure_vector_cache(self, conn: sqlite3.Connection) -> Dict[int, Tuple[np.ndarray, List[str], List[str]]]:
        """Builds or returns the normalized per-dimension vector matrices for fast search."""
        data_version = self._get_data_version(conn)
        with self._cache_lock:
            if (
                self._cached_gen == self._mutation_gen
                and self._cached_data_version == data_version
                and self._matrix_by_dim
            ):
                return self._matrix_by_dim

        rows = conn.execute("SELECT id, document_id, embedding FROM document_chunks").fetchall()
        grouped_blobs: Dict[int, List[bytes]] = {}
        grouped_ids: Dict[int, List[str]] = {}
        grouped_doc_ids: Dict[int, List[str]] = {}

        for row in rows:
            blob = row["embedding"]
            blen = len(blob) if blob else 0
            if blen == 0 or (blen & 3) != 0:
                continue
            dim = blen >> 2  # float32 = 4 bytes
            blobs = grouped_blobs.get(dim)
            if blobs is None:
                grouped_blobs[dim] = [blob]
                grouped_ids[dim] = [row["id"]]
                grouped_doc_ids[dim] = [row["document_id"]]
            else:
                blobs.append(blob)
                grouped_ids[dim].append(row["id"])
                grouped_doc_ids[dim].append(row["document_id"])

        new_cache: Dict[int, Tuple[np.ndarray, List[str], List[str]]] = {}
        for dim, blobs in grouped_blobs.items():
            # Single contiguous allocation + in-place row normalization
            mat = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(-1, dim).copy()
            norms = np.linalg.norm(mat, axis=1)
            if np.all(norms > 0.0):
                mat /= norms[:, np.newaxis]
                ids = grouped_ids[dim]
                doc_ids = grouped_doc_ids[dim]
            else:
                valid_mask = norms > 0.0
                if not np.any(valid_mask):
                    continue
                mat = mat[valid_mask]
                mat /= norms[valid_mask, np.newaxis]
                ids = [cid for cid, ok in zip(grouped_ids[dim], valid_mask) if ok]
                doc_ids = [did for did, ok in zip(grouped_doc_ids[dim], valid_mask) if ok]
            new_cache[dim] = (mat, ids, doc_ids)

        with self._cache_lock:
            self._matrix_by_dim = new_cache
            self._cached_gen = self._mutation_gen
            self._cached_data_version = data_version
            return self._matrix_by_dim

    def initialize(self) -> None:
        """Creates the documents and document_chunks tables with required indexes."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filepath TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                last_modified REAL NOT NULL,
                indexed_at REAL NOT NULL,
                is_authoritative INTEGER NOT NULL DEFAULT 0,
                publication_year INTEGER,
                is_recent INTEGER NOT NULL DEFAULT 0
            )
        """)

        # Idempotent schema migration for existing SQLite databases
        existing_cols = {row["name"] for row in cursor.execute("PRAGMA table_info(documents)").fetchall()}
        if "is_authoritative" not in existing_cols:
            cursor.execute("ALTER TABLE documents ADD COLUMN is_authoritative INTEGER NOT NULL DEFAULT 0")
        if "publication_year" not in existing_cols:
            cursor.execute("ALTER TABLE documents ADD COLUMN publication_year INTEGER")
        if "is_recent" not in existing_cols:
            cursor.execute("ALTER TABLE documents ADD COLUMN is_recent INTEGER NOT NULL DEFAULT 0")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text_content TEXT NOT NULL,
                embedding BLOB NOT NULL,
                metadata TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
            )
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks(document_id)")
        conn.commit()
        self._invalidate_cache()
        logger.info(f"Database initialized at {self.db_path}")

    def upsert_document(self, doc: DocumentMetadata, chunks: List[Chunk]) -> None:
        """Upserts document metadata and its chunks within a single transaction."""
        conn = self._get_connection()
        cursor = conn.cursor()
        filepath_str = str(doc.filepath)
        try:
            # Remove any prior document record (and its chunks) at this filepath,
            # even if its document ID changed between versions.
            existing = cursor.execute(
                "SELECT id FROM documents WHERE filepath = ?", (filepath_str,)
            ).fetchone()
            if existing is not None:
                old_id = existing["id"]
                cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (old_id,))
                if old_id != doc.id:
                    cursor.execute("DELETE FROM documents WHERE id = ?", (old_id,))

            cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc.id,))
            cursor.execute(
                """
                INSERT OR REPLACE INTO documents (
                    id, filepath, filename, file_hash, last_modified, indexed_at,
                    is_authoritative, publication_year, is_recent
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.id,
                    filepath_str,
                    doc.filename,
                    doc.file_hash,
                    doc.last_modified,
                    doc.last_modified,
                    int(doc.is_authoritative),
                    doc.publication_year,
                    int(doc.is_recent),
                ),
            )

            if chunks:
                cursor.executemany(
                    """
                    INSERT INTO document_chunks (id, document_id, chunk_index, text_content, embedding, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        (
                            chunk.id,
                            chunk.document_id,
                            chunk.chunk_index,
                            chunk.text_content,
                            np.asarray(chunk.embedding, dtype=np.float32).tobytes(),
                            json.dumps(chunk.metadata),
                        )
                        for chunk in chunks
                    ),
                )

            conn.commit()
            self._invalidate_cache()
            logger.info(f"Upserted document {doc.id} with {len(chunks)} chunks.")
        except Exception:
            conn.rollback()
            raise

    def delete_document(self, filepath: Path) -> None:
        """Deletes a document and all of its associated chunks."""
        conn = self._get_connection()
        cursor = conn.cursor()
        filepath_str = str(filepath)
        row = cursor.execute("SELECT id FROM documents WHERE filepath = ?", (filepath_str,)).fetchone()
        if row is not None:
            doc_id = row["id"]
            cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
            cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            conn.commit()
            self._invalidate_cache()
            logger.info(f"Deleted document at {filepath}")
        else:
            logger.warning(f"Document not found at {filepath}, nothing to delete.")

    def search_similar_chunks(
        self,
        query_vector: np.ndarray,
        top_k: int,
        min_similarity: Optional[float] = None,
        max_per_document: Optional[int] = None,
    ) -> List[Chunk]:
        """Computes vectorized cosine similarity and returns top-K matching chunks."""
        if top_k <= 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).ravel()
        if q.size == 0:
            return []
        norm_q = float(np.linalg.norm(q))
        if norm_q == 0.0:
            return []
        q_unit = q / norm_q
        dim = int(q.shape[0])

        conn = self._get_connection()
        cache = self._ensure_vector_cache(conn)
        if dim not in cache:
            if cache:
                logger.warning(
                    f"Query embedding dimension {dim} does not match stored dimensions {list(cache.keys())}."
                )
            return []

        mat, chunk_ids, doc_ids = cache[dim]
        scores = mat @ q_unit
        n = int(scores.shape[0])

        if max_per_document is None and min_similarity is None and n > top_k * 4:
            part_idx = np.argpartition(scores, -top_k)[-top_k:]
            ranked_indices = part_idx[np.argsort(scores[part_idx])[::-1]]
        else:
            ranked_indices = np.argsort(scores)[::-1]

        selected_ids: List[str] = []
        per_doc_counts: Dict[str, int] = {}
        for idx in ranked_indices:
            score = float(scores[idx])
            if min_similarity is not None and score < min_similarity:
                break
            if max_per_document is not None:
                did = doc_ids[idx]
                if per_doc_counts.get(did, 0) >= max_per_document:
                    continue
                per_doc_counts[did] = per_doc_counts.get(did, 0) + 1
            selected_ids.append(chunk_ids[idx])
            if len(selected_ids) >= top_k:
                break

        if not selected_ids:
            return []

        placeholders = ",".join("?" for _ in selected_ids)
        rows = conn.execute(
            f"SELECT id, document_id, chunk_index, text_content, embedding, metadata "
            f"FROM document_chunks WHERE id IN ({placeholders})",
            selected_ids,
        ).fetchall()
        row_by_id = {row["id"]: row for row in rows}

        result_chunks: List[Chunk] = []
        for cid in selected_ids:
            row = row_by_id.get(cid)
            if row is None:
                continue
            result_chunks.append(
                Chunk(
                    id=row["id"],
                    document_id=row["document_id"],
                    chunk_index=row["chunk_index"],
                    text_content=row["text_content"],
                    embedding=np.frombuffer(row["embedding"], dtype=np.float32).copy(),
                    metadata=json.loads(row["metadata"]),
                )
            )
        return result_chunks

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentMetadata:
        return DocumentMetadata(
            id=row["id"],
            filepath=Path(row["filepath"]),
            filename=row["filename"],
            file_hash=row["file_hash"],
            last_modified=row["last_modified"],
            is_authoritative=bool(row["is_authoritative"]),
            publication_year=row["publication_year"],
            is_recent=bool(row["is_recent"]),
        )

    def get_document_by_path(self, filepath: Path) -> Optional[DocumentMetadata]:
        """Retrieves document metadata by its file path."""
        conn = self._get_connection()
        row = conn.execute(
            """
            SELECT id, filepath, filename, file_hash, last_modified,
                   is_authoritative, publication_year, is_recent
            FROM documents WHERE filepath = ?
            """,
            (str(filepath),),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_document(row)

    def get_documents_by_ids(self, doc_ids: List[str]) -> Dict[str, DocumentMetadata]:
        """Bulk-fetches document metadata for a set of document IDs."""
        unique_ids = list(dict.fromkeys(doc_ids))
        if not unique_ids:
            return {}
        conn = self._get_connection()
        placeholders = ",".join("?" for _ in unique_ids)
        rows = conn.execute(
            f"""
            SELECT id, filepath, filename, file_hash, last_modified,
                   is_authoritative, publication_year, is_recent
            FROM documents WHERE id IN ({placeholders})
            """,
            unique_ids,
        ).fetchall()
        return {row["id"]: self._row_to_document(row) for row in rows}

    def list_document_paths(self) -> List[Path]:
        """Returns all indexed document file paths."""
        conn = self._get_connection()
        rows = conn.execute("SELECT filepath FROM documents").fetchall()
        return [Path(row["filepath"]) for row in rows]

    def migrate_relative_paths(self) -> int:
        """Resolves any relative filepaths in the documents table to absolute paths."""
        conn = self._get_connection()
        cursor = conn.cursor()
        rows = cursor.execute("SELECT id, filepath FROM documents").fetchall()
        migrated = 0
        for row in rows:
            p = Path(row["filepath"])
            if not p.is_absolute():
                resolved_p = str(p.resolve())
                cursor.execute("UPDATE documents SET filepath = ? WHERE id = ?", (resolved_p, row["id"]))
                migrated += 1
        if migrated:
            conn.commit()
            self._invalidate_cache()
        return migrated
