from datetime import datetime
import hashlib
import os
from pathlib import Path
from typing import List, Optional, Sequence

import tqdm
from loguru import logger

from jwrag.chunker import TextChunker
from jwrag.cli import TUIRenderer
from jwrag.clients import OllamaSynthesisEngine
from jwrag.cloud_client import CloudSynthesisEngine
from jwrag.config import load_config
from jwrag.directory_watcher import DirectoryWatcher
from jwrag.interfaces import IDocumentParser, ISynthesisEngine, ITriageEngine, IVectorStore
from jwrag.models import Chunk, DocumentMetadata, Reference, SynthesisResult, TriageReport
from jwrag.parsers import PdfParser, TextMarkdownParser
from jwrag.retriever import JudgmentRetriever
from jwrag.triage import CloudTriageEngine, OllamaTriageEngine
from jwrag.vector_store import SQLiteVectorStore


def compute_file_hash(filepath: Path) -> str:
    """Computes a streaming MD5 checksum for change detection."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def compute_document_id(filepath: Path) -> str:
    """Derives a stable document primary key from the canonical resolved file path."""
    return hashlib.sha256(str(filepath.resolve()).encode("utf-8")).hexdigest()


class DocumentIngester:
    """Coordinates document parsing, System-1 metadata classification, chunking, embedding, and upserts."""

    def __init__(
        self,
        store: IVectorStore,
        engine: ISynthesisEngine,
        parsers: Optional[List[IDocumentParser]] = None,
        chunker: Optional[TextChunker] = None,
        triage_engine: Optional[ITriageEngine] = None,
        recency_years: int = 3,
    ) -> None:
        self.store = store
        self.engine = engine
        self.parsers: List[IDocumentParser] = parsers if parsers is not None else [TextMarkdownParser(), PdfParser()]
        self.chunker: TextChunker = chunker if chunker is not None else TextChunker()
        self.triage_engine = triage_engine
        self.recency_years = recency_years

    def find_parser(self, filepath: Path) -> Optional[IDocumentParser]:
        """Returns the first registered parser capable of handling filepath."""
        return next((p for p in self.parsers if p.can_parse(filepath)), None)

    def delete_file(self, filepath: Path) -> None:
        """Removes a document and its chunks from the vector store."""
        resolved = filepath.resolve()
        self.store.delete_document(resolved)

    def ingest_file(self, filepath: Path) -> None:
        """Parses, classifies, chunks, embeds, and upserts a single document into the vector store."""
        resolved = filepath.resolve()
        parser = self.find_parser(resolved)
        if not parser:
            logger.warning(f"No parser found for {resolved}")
            return

        try:
            segments = parser.extract_text_with_metadata(resolved)
            file_hash = compute_file_hash(resolved)
            doc_id = compute_document_id(resolved)

            is_authoritative = False
            publication_year: Optional[int] = None
            is_recent = False
            if self.triage_engine is not None and segments:
                front_matter = "\n\n".join(str(seg.get("text", "")) for seg in segments[:5])[:2000]
                is_authoritative, publication_year, is_recent = self.triage_engine.classify_document(
                    resolved.name,
                    front_matter,
                    current_year=datetime.now().year,
                    recency_years=self.recency_years,
                )

            if isinstance(TextChunker, type) and isinstance(self.chunker, TextChunker):
                raw_chunks = self.chunker.create_chunks_from_segments(segments, doc_id, filename=resolved.name)
            else:
                raw_chunks = []
                for page in segments:
                    meta = page.copy()
                    meta.pop("text", None)
                    meta["filename"] = resolved.name
                    raw_chunks.extend(self.chunker.create_chunks(page["text"], doc_id, meta))

            logger.info(f"Generating embeddings for {len(raw_chunks)} chunks...")
            embedded_chunks: List[Chunk] = []
            for chunk_idx, chunk in enumerate(tqdm.tqdm(raw_chunks, desc=f"Embedding {resolved.name}")):
                embedding = self.engine.generate_embedding(chunk.text_content)
                embedded_chunks.append(
                    Chunk(
                        id=f"{doc_id}_{chunk_idx}",
                        document_id=doc_id,
                        chunk_index=chunk_idx,
                        text_content=chunk.text_content,
                        embedding=embedding,
                        metadata=chunk.metadata,
                    )
                )

            doc_meta = DocumentMetadata(
                id=doc_id,
                filepath=resolved,
                filename=resolved.name,
                file_hash=file_hash,
                last_modified=os.path.getmtime(resolved),
                is_authoritative=is_authoritative,
                publication_year=publication_year,
                is_recent=is_recent,
            )
            self.store.upsert_document(doc_meta, embedded_chunks)
            logger.info(
                f"Successfully upserted {resolved} "
                f"(precedence={doc_meta.precedence_label}, year={publication_year})"
            )
        except Exception as e:
            logger.error(f"Error processing {resolved}: {e}")

    def handle_event(self, event_type: str, filepath: Path) -> None:
        """Handles a filesystem sync event emitted by DirectoryWatcher."""
        resolved = filepath.resolve()
        logger.info(f"Sync event: {event_type} -> {resolved}")
        if event_type == "deleted":
            self.delete_file(resolved)
        elif event_type in ("created", "modified"):
            self.ingest_file(resolved)


class JWRAGApp:
    """Main application wiring storage, directory sync, dual-process retrieval/synthesis, and TUI."""

    def __init__(self, db_path: Path, doc_dir: Path) -> None:
        self.store = SQLiteVectorStore(db_path)
        self.store.initialize()

        config = load_config()
        if config.engine_type == "cloud":
            cloud_engine = CloudSynthesisEngine(
                api_key=config.cloud_api_key or "",
                base_url=config.base_url,
                embedding_model=config.embedding_model,
                synthesis_model=config.synthesis_model,
            )
            self.engine: ISynthesisEngine = cloud_engine
            self.triage_engine: ITriageEngine = CloudTriageEngine(
                api_key=config.cloud_api_key or "",
                base_url=config.base_url,
                triage_model=config.triage_model,
                sanitizer=cloud_engine.sanitizer,
            )
        else:
            self.engine = OllamaSynthesisEngine(
                base_url=config.base_url,
                embedding_model=config.embedding_model,
                synthesis_model=config.synthesis_model,
            )
            self.triage_engine = OllamaTriageEngine(
                base_url=config.base_url,
                triage_model=config.triage_model,
            )

        self.renderer = TUIRenderer()
        self.watcher = DirectoryWatcher(debounce_seconds=0.3, recursive=True)
        self.ingester = DocumentIngester(
            store=self.store,
            engine=self.engine,
            parsers=[TextMarkdownParser(), PdfParser()],
            chunker=TextChunker(),
            triage_engine=self.triage_engine,
            recency_years=config.recency_years,
        )

        self.watcher.start(doc_dir, self.ingester.handle_event)
        self._reconcile_repository(doc_dir)

    @property
    def parsers(self) -> List[IDocumentParser]:
        return self.ingester.parsers

    @parsers.setter
    def parsers(self, value: List[IDocumentParser]) -> None:
        self.ingester.parsers = value

    @property
    def chunker(self) -> TextChunker:
        return self.ingester.chunker

    @chunker.setter
    def chunker(self, value: TextChunker) -> None:
        self.ingester.chunker = value

    def _reconcile_repository(self, doc_dir: Path) -> None:
        """Migrates relative DB paths, removes deleted files, and indexes new/changed files."""
        try:
            self.store.migrate_relative_paths()
        except Exception as e:
            logger.error(f"Error migrating database paths: {e}")

        try:
            for db_filepath in self.store.list_document_paths():
                if not db_filepath.exists():
                    logger.info(f"File deleted while app was closed: {db_filepath.name}")
                    self.ingester.delete_file(db_filepath)
        except Exception as e:
            logger.error(f"Error during initial DB cleanup: {e}")

        logger.info("Scanning for new or modified documents...")
        for filepath in sorted(doc_dir.rglob("*")):
            if not filepath.is_file():
                continue

            resolved = filepath.resolve()
            if not self.ingester.find_parser(resolved):
                continue

            try:
                current_hash = compute_file_hash(resolved)
            except (FileNotFoundError, PermissionError):
                continue

            self.watcher.seed_hash(resolved, current_hash)

            existing_doc = self.store.get_document_by_path(resolved)
            if not existing_doc or existing_doc.file_hash != current_hash:
                logger.info(f"Discovered unindexed or changed file: {resolved.name}")
                self.ingester.ingest_file(resolved)

    @staticmethod
    def _build_fallback_references(chunks: Sequence[Chunk]) -> List[Reference]:
        """Builds grounded, deduplicated fallback references preserving chunk markers."""
        fallback_refs: List[Reference] = []
        seen = set()
        for chunk in chunks:
            fname = str(chunk.metadata.get("filename", "Unknown"))
            raw_markers = chunk.metadata.get("markers", {})
            markers = (
                {str(k): str(v) for k, v in raw_markers.items()}
                if isinstance(raw_markers, dict)
                else {}
            )
            key = (fname, tuple(sorted(markers.items())))
            if key not in seen:
                fallback_refs.append(Reference(filename=fname, markers=markers))
                seen.add(key)
        return fallback_refs

    def process_query(self, query: str) -> str:
        """Executes the 3-stage dual-process judgment-weighted retrieval and synthesis pipeline."""
        print("Embedding query...")
        query_vector = self.engine.generate_embedding(query)

        print("Searching top-50 candidates...")
        candidates = self.store.search_similar_chunks(query_vector, top_k=50)

        # Deterministic pre-pruning (neighbor collapse + soft per-doc cap)
        pruned = JudgmentRetriever.collapse_neighbor_chunks(candidates, max_per_doc=6)

        print("Triaging relevance (Stage 1)...")
        relevant = self.triage_engine.filter_relevant_chunks(query, pruned, batch_size=10, max_keep=15)

        # Deterministic cross-document balancing + binary precedence tagging
        docs_by_id = self.store.get_documents_by_ids([c.document_id for c in relevant])
        balanced = JudgmentRetriever.balance_and_tag_precedence(
            relevant, docs_by_id, max_per_doc=2, max_total=10
        )

        print("Detecting conflicts (Stage 2)...")
        triage_report: TriageReport = self.triage_engine.detect_conflicts(query, balanced)

        print("Synthesizing perspectives (Stage 3)...")
        result = self.engine.synthesize(
            query,
            triage_report.selected_chunks,
            triage_report=triage_report,
        )

        final_result = result
        if not final_result.references:
            final_result = SynthesisResult(
                query=result.query,
                options=result.options,
                references=self._build_fallback_references(triage_report.selected_chunks),
                conflicts=result.conflicts,
                has_genuine_conflict=result.has_genuine_conflict,
            )

        return self.renderer.render_result(final_result)

    def stop(self) -> None:
        """Gracefully stops the directory watcher and closes engine resources."""
        self.watcher.stop()
        if hasattr(self.engine, "close"):
            self.engine.close()
        if hasattr(self.triage_engine, "close"):
            self.triage_engine.close()


def run() -> None:
    """Interactive CLI entrypoint for JWRAG."""
    db_path = Path("jwrag_index.db")
    doc_dir = Path("./documents")
    doc_dir.mkdir(parents=True, exist_ok=True)

    app = JWRAGApp(db_path, doc_dir)
    if isinstance(app.engine, OllamaSynthesisEngine) and not app.engine.check_health():
        logger.warning("Local Ollama server did not respond to /api/tags health check.")

    print("JWRAG Ready. Type 'exit' to quit.")
    try:
        while True:
            query = input("\n> ")
            if not query.strip():
                continue
            if query.strip().lower() in ("exit", "quit"):
                break
            result = app.process_query(query)
            print(result)
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()


if __name__ == "__main__":
    run()
