# JWRAG Technical Specifications

## System Overview

JWRAG (Judgment-Weighted Retrieval-Augmented Generation) is a multi-discipline, local-first decision-support system that recursively watches and indexes sensitive text documents (`.txt`, `.md`, searchable `.pdf`) from a local directory. Rather than returning flat single-answer QA from unweighted top-K chunks, JWRAG runs a **dual-process pipeline (System-1 triage → System-2 synthesis)** combining deterministic source balancing, binary source precedence (`Authority+Recency > Authority > Recency > Standard`), and explicit conflict detection to produce multi-perspective options backed by verifiable typographic citations.

The core value proposition of JWRAG includes:
1. **Privacy by Design:** Default **Local Mode** (`JWRAG_ENGINE=local`) is 100% air-gapped with zero non-localhost egress (via local Ollama). Optional **Cloud Mode** (`JWRAG_ENGINE=cloud`) routes to OpenAI-compatible APIs strictly behind local Microsoft Presidio PII scrubbing (`DataSanitizer.anonymize_many`) with full citation and triage parity.
2. **Automated Recursive Synchronization:** Debounced directory watching automatically handles file creations, edits, moves/renames, and deletions without restarting, maintaining SQLite referential integrity (`PRAGMA foreign_keys = ON`, WAL mode, canonical path-derived `doc_id`).
3. **Dual-Process Judgment-Weighted Pipeline:** High-recall Top-50 vectorized search → deterministic neighbor collapse → batched System-1 relevance gating → cross-document balancing & binary precedence tagging → single-call System-1 conflict detection → System-2 multi-perspective synthesis.
4. **Verifiable Multi-Discipline Citations:** Grounded file citations with calibrated physical page numbers (Roman-numeral front-matter offsets) and standard typographic diacritics (`Part`, `Ch.`, `Art.`, `§`, `p.`, `¶`).

---

## Architecture Diagram

The system follows a modular architecture consisting of the **Directory Synchronization Pipeline** and the **Retrieval & Synthesis Query Pipeline**.

```mermaid
graph TD
    subgraph Synchronizer [Directory Synchronization Pipeline]
        Watch[Directory Watcher: watchdog] -->|FileSystem Events| SyncMgr[Index Sync Manager]
        SyncMgr -->|Check Hash & Timestamp| DBCheck{Is File Changed?}
        DBCheck -->|Yes| Parse[Document Parser: pypdf/txt/md]
        DBCheck -->|No / Skip| Idle[Idle / Log]
        Parse -->|Segments + Markers| Chunk[Contextual Chunker]
        Parse -->|Front Matter| Classify[System-1 Metadata Classifier: Authority & Recency]
        Chunk -->|Text Segments| Embed[Embedding Client: Local/Cloud]
        Embed -->|Dense Vectors| SQLite[(SQLite Database: jwrag_index.db)]
        Classify -->|Precedence Metadata| SQLite
        SyncMgr -->|Deleted / Moved Event| Purge[Purge Vectors & Metadata]
        Purge --> SQLite
    end

    subgraph QueryEngine [Dual-Process Judgment-Weighted Retrieval & Synthesis Pipeline]
        TUI[Terminal User Interface] -->|Query String| QueryEmbed[Query Embedder]
        QueryEmbed -->|Query Vector| Search[Vector Searcher: Top-50 Vectorized Cosine]
        Search -->|Top-50 Candidates| PrePrune[Deterministic Pre-Pruning: Neighbor Collapse + Soft Cap]
        PrePrune -->|~25-30 Passages| Sys1Gate[Stage 1: System-1 Relevance Gate - Batched]
        Sys1Gate -->|Relevant Passages| Balance[Deterministic Cross-Doc Balancing + Binary Precedence]
        Balance -->|8-10 Tagged Passages| Sys1Conflict[Stage 2: System-1 Conflict Detection & Semantic Dedup]
        Sys1Conflict -->|Curated Passages + Conflict Map| Synthesizer[Stage 3: System-2 Synthesis Engine]
        Synthesizer -->|Validate, Ground & Format Perspectives + Conflicts| TUI
    end
```

---

## Data Design

JWRAG stores all metadata and vector embeddings locally inside a single SQLite database (`jwrag_index.db`). Storing both structured document records and vector arrays (as raw byte blobs) in a single SQLite instance simplifies dependency management and transactional integrity.

### SQLite Schema

```sql
-- Track documents in the watched directory
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,                -- Stable SHA-256 of canonical resolved filepath
    filepath TEXT UNIQUE NOT NULL,      -- Canonical absolute file path
    filename TEXT NOT NULL,             -- Base name of the file
    file_hash TEXT NOT NULL,            -- MD5 checksum to detect content changes
    last_modified REAL NOT NULL,        -- Unix timestamp of last modification
    indexed_at REAL NOT NULL,           -- Timestamp of last indexing
    is_authoritative INTEGER NOT NULL DEFAULT 0, -- Binary authority flag (System-1 classified)
    publication_year INTEGER,           -- Extracted publication/revision year (nullable)
    is_recent INTEGER NOT NULL DEFAULT 0 -- Binary recency flag derived from publication_year
);

-- Store document chunks and their associated vector embeddings
CREATE TABLE IF NOT EXISTS document_chunks (
    id TEXT PRIMARY KEY,                -- Unique chunk ID (e.g., doc_id_index)
    document_id TEXT NOT NULL,          -- Foreign key referencing documents.id
    chunk_index INTEGER NOT NULL,       -- Ordering index of chunk in document
    text_content TEXT NOT NULL,         -- Actual text segment
    embedding BLOB NOT NULL,            -- Serialized float array (e.g. np.ndarray.tobytes())
    metadata TEXT NOT NULL,             -- JSON string storing arbitrary metadata (page, etc.)
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
);

-- Create index for quick chunk lookups by document
CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks(document_id);
```

### Data Transfer Objects (DTOs)
The system will pass data between modules using immutable Python `dataclasses`.

```python
import dataclasses
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

@dataclasses.dataclass(frozen=True)
class DocumentMetadata:
    id: str
    filepath: Path
    filename: str
    file_hash: str
    last_modified: float
    is_authoritative: bool = False
    publication_year: Optional[int] = None
    is_recent: bool = False

    @property
    def precedence_tier(self) -> int:
        """Binary precedence: Authority+Recency (3) > Authority (2) > Recency (1) > Standard (0)."""
        return (2 if self.is_authoritative else 0) + (1 if self.is_recent else 0)

    @property
    def precedence_label(self) -> str:
        labels = {3: "Authority+Recency", 2: "Authority", 1: "Recency", 0: "Standard"}
        return labels[self.precedence_tier]

@dataclasses.dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    chunk_index: int
    text_content: str
    embedding: np.ndarray
    metadata: Dict[str, Any]

@dataclasses.dataclass(frozen=True)
class ConflictPair:
    chunk_a_id: str
    chunk_b_id: str
    tension: str

@dataclasses.dataclass(frozen=True)
class TriageReport:
    selected_chunks: List[Chunk]
    conflicts: List[ConflictPair] = dataclasses.field(default_factory=list)
    has_genuine_conflict: bool = False
    dropped_duplicate_ids: List[str] = dataclasses.field(default_factory=list)

@dataclasses.dataclass(frozen=True)
class SynthesisOption:
    title: str
    reasoning: str
    conclusions: List[str]

@dataclasses.dataclass(frozen=True)
class Reference:
    filename: str
    markers: Dict[str, str] = dataclasses.field(default_factory=dict)

@dataclasses.dataclass(frozen=True)
class SynthesisResult:
    query: str
    options: List[SynthesisOption]
    references: List[Reference]
    conflicts: List[ConflictPair] = dataclasses.field(default_factory=list)
    has_genuine_conflict: Optional[bool] = None
```

---

## Modeling Approach

JWRAG runs 100% offline via a local Ollama server by default (`JWRAG_ENGINE=local`), and supports an optional OpenAI-compatible cloud backend (`JWRAG_ENGINE=cloud`) protected by local Microsoft Presidio PII scrubbing (`DataSanitizer.anonymize_many`).

### 1. Embedding Model & Vectorized Search
- **Model:** Local default `qwen3-embedding:4b` (cloud default `text-embedding-3-small`), configurable via `JWRAG_EMBEDDING_MODEL`.
- **Integration:** Local embeddings via Ollama `/api/embeddings`; cloud embeddings via batched `OpenAI.embeddings.create` behind PII scrubbing.
- **Retrieval:** `SQLiteVectorStore` caches per-dimension normalized `float32` matrices (invalidated automatically on write or `PRAGMA data_version` change) and executes a single BLAS `mat @ q_unit` multiply, gracefully skipping dimension mismatches instead of crashing.

### 2. Multi-Discipline Context Ingestion & Contextual Chunking
- **Text & Markdown Parsing (`TextMarkdownParser`):**
   - Reads UTF-8 text and splits into structural paragraphs using pre-compiled regexes for blank lines, numbered/parenthesized paragraphs (`1.`, `(a)`), and structural headings.
   - Tracks active `part`, `chapter`, `article`, and `section` (`§`) markers across legal, medical, engineering, financial, academic, and operational documents.
- **Searchable PDF Parsing (`PdfParser`):**
   - Extracts page text via `pypdf` with four-tier page-label resolution:
     1. Native `/PageLabels` catalog (only when present in PDF root or non-default).
     2. Subject-index offset calibration (multi-term consensus over body pages excluding index pages) or generic front-matter detection (`©`, `Copyright`, `ISBN`/`ISSN`, `Table of Contents`, `Preface`, `Foreword`, `Abstract`, `Introduction` → body start `Chapter/Part/Article 1|I`), assigning Roman numerals (`i, ii, ...`) to front-matter pages.
     3. Header/footer printed page heuristic.
     4. 1-indexed fallback.
   - Tracks multi-discipline structural markers (`part`, `chapter`, `article`, `section`) and explicit printed paragraph numbers.
- **Contextual Chunking Strategy (`TextChunker.create_chunks_from_segments`):**
   - Groups consecutive short paragraphs within the same structural boundary `(page, part, chapter, article, section)` up to **1,024 characters** with **200-character overlap** (hierarchical separators `["\n\n", "\n", ". ", " ", ""]`), preventing isolated-paragraph fragmentation while preserving paragraph ranges (e.g., `¶ 1-3`).
- **Metadata Tagging:** Each chunk stores `filename` and a dynamic `markers` dictionary (`part`, `chapter`, `article`, `section`, `clause`, `page`, `paragraph`).

### 3. Dual-Process Judgment-Weighted Pipeline (System-1 Triage → System-2 Synthesis)

To eliminate brittle language-dependent cosine thresholds (`min_similarity`) and avoid one-sided context windows, JWRAG uses a fast **System-1 triage model** (`JWRAG_TRIAGE_MODEL`, local default: `strands-decider:2b-mlx-bf16`; cloud default: `gemini-decision-2`, or `jev-1.16` / `gemini-decision-1`) alongside deterministic metadata rules before invoking the heavier **System-2 synthesis model** (`JWRAG_SYNTHESIS_MODEL`, local default: `gemma4:26b-mlx`; cloud default: `gpt-6.2-sol`).

#### Binary Precedence Rule (No Tunable Float Weights)
Each document is classified **once at ingestion time** by System-1 inspecting its filename and front matter into two binary flags:
- `is_authoritative` (`bool`): binding statute, formal standard, official policy, clinical guideline, or primary specification vs. informal memo, draft, or commentary.
- `is_recent` (`bool`): derived from extracted `publication_year` within `JWRAG_RECENCY_YEARS` (default: `3`).

These define a strict, user-legible 4-tier binary precedence hierarchy:
1. **`Authority+Recency` (Tier 3)** — overrules all
2. **`Authority` (Tier 2)** — overrules recency alone
3. **`Recency` (Tier 1)** — overrules undated/older informal sources
4. **`Standard` (Tier 0)** — baseline

#### Retrieval & Triage Funnel
1. **Vector Recall (`SQLiteVectorStore`):** Retrieve **top-50** candidates via vectorized cached cosine similarity (`<1 ms`), with no hardcoded `min_similarity` threshold.
2. **Deterministic Pre-Pruning (`JudgmentRetriever`):** Collapse immediately adjacent chunks from the same document (`abs(chunk_index_a - chunk_index_b) <= 1`) and apply a soft per-document ceiling (default `6`) → shrinks 50 candidates to ~25–30 distinct passages in `<0.1 ms`.
3. **Stage 1 — System-1 Relevance Gate (`ITriageEngine.filter_relevant_chunks`):** Run small batches (~10 compact chunk previews per call) through `strands-decider:2b-mlx-bf16` for discrete relevance classification (`high` / `medium` / `drop`). Keep only relevant passages (up to `15`), warming the System-1 model in memory.
4. **Deterministic Cross-Doc Balancing + Precedence Tagging (`JudgmentRetriever`):** Enforce cross-document balance (default `max_per_doc=2`, `max_total=10`, with backfill when fewer distinct documents exist) and attach binary precedence tags (`Authority+Recency`, `Authority`, `Recency`, `Standard`).
5. **Stage 2 — System-1 Conflict Detection & Semantic Dedup (`ITriageEngine.detect_conflicts`):** A single call over the 8–10 balanced passages identifies concrete tensions/contradictions (`ConflictPair`), flags cross-document semantic duplicates to drop, and reports `has_genuine_conflict`.
6. **Stage 3 — System-2 Judgment Synthesis (`ISynthesisEngine.synthesize`):** Receives the curated passages prefixed with `[Document, Markers, Precedence]` plus the explicit `DETECTED CONFLICTS` block. When genuine tension exists, System-2 frames contrasting options around the real conflicts and notes governing precedence; when sources agree, it avoids manufacturing artificial disagreement.

### 4. Judgment Synthesis (LLM — Stage 3)
- **Model:** Local Ollama model configured via `JWRAG_SYNTHESIS_MODEL` (default `gemma4:26b-mlx`) or Cloud API via `CloudSynthesisEngine` (default `gpt-6.2-sol`, behind local Presidio PII scrubbing). Both inherit from `BaseSynthesisEngine` (`jwrag/synthesis_base.py`) for identical prompt construction, retry escalation, JSON recovery, and filename reference grounding.
- **Prompt Architecture:** Directs the LLM to weigh binary source precedence (`Authority+Recency > Authority > Recency > Standard`), address Stage-2 `DETECTED CONFLICTS & TENSIONS` (or avoid fabricated disagreement when sources agree), and return strict JSON with `options` and grounded `references`:

```
You are JWRAG (Judgment-Weighted RAG), a multi-perspective decision-support engine applicable across legal, medical, engineering, financial, academic, and operational domains.
Analyze the provided document context below to answer the user's query.

INSTRUCTIONS:
1. Provide at least two distinct, non-identical judgment options or perspectives grounded in actual tensions or implementation trade-offs in the context.
2. Respect binary source precedence when weighing rules: Authority+Recency > Authority > Recency > Standard.
3. For each option, specify: Title, Detailed Reasoning, and Key Conclusions.
4. Reference ONLY the provided context.
5. Format your output strictly in JSON with `options` and `references` (filename + markers).
6. Populate `references` using ONLY filenames and markers from the CONTEXT blocks.

---
CONTEXT:
(Each chunk prefixed with [Document: {filename}, Markers: {markers}, Precedence: {precedence_label}])
{context_text}
---
DETECTED CONFLICTS & TENSIONS (or TRIAGE ASSESSMENT):
{triage_section}
---
USER QUERY:
{query_text}
```

---

## Interfaces / APIs

Every module is designed around abstract interfaces (`abc.ABC`) to support swappable components and rigid Test-Driven Development (TDD).

### 1. Document Watcher & Synchronizer
```python
import abc
from pathlib import Path
from typing import Callable

class IDirectoryWatcher(abc.ABC):
     @abc.abstractmethod
    def start(self, directory_path: Path, callback: Callable[[str, Path], None]) -> None:
         """Starts watching the target directory. Triggers callback on file events.
        
        Args:
            directory_path: The Path of the directory to monitor.
            callback: Function to invoke. Signature: callback(event_type: str, file_path: Path)
                      event_type can be 'created', 'modified', or 'deleted'.
         """
        pass

     @abc.abstractmethod
    def stop(self) -> None:
         """Stops watching the directory."""
        pass
```

### 2. Document Parser
```python
class IDocumentParser(abc.ABC):
     @abc.abstractmethod
    def can_parse(self, filepath: Path) -> bool:
         """Checks if this parser supports the file extension."""
        pass

     @abc.abstractmethod
    def extract_text_with_metadata(self, filepath: Path) -> List[Dict[str, Any]]:
         """Extracts text content and metadata from the document.
        
        Returns:
            A list of dicts, each representing a page or section:
             [{"text": "page/section text", "page_number": 1, ...}]
         """
        pass
```

### 3. Vector Database / Store
```python
class IVectorStore(abc.ABC):
     @abc.abstractmethod
    def initialize(self) -> None:
         """Sets up database tables and schemas."""
        pass

     @abc.abstractmethod
    def upsert_document(self, doc: DocumentMetadata, chunks: List[Chunk]) -> None:
         """Saves or updates document metadata and its associated chunks in a single transaction."""
        pass

     @abc.abstractmethod
    def delete_document(self, filepath: Path) -> None:
         """Deletes all records and chunks associated with the file path."""
        pass

     @abc.abstractmethod
    def search_similar_chunks(self, query_vector: np.ndarray, top_k: int) -> List[Chunk]:
         """Performs cosine similarity search against stored embeddings."""
        pass

     @abc.abstractmethod
    def get_document_by_path(self, filepath: Path) -> Optional[DocumentMetadata]:
         """Retrieves document metadata if file is indexed."""
        pass
```

### 4. System-1 Triage Engine
```python
class ITriageEngine(abc.ABC):
    @abc.abstractmethod
    def classify_document(
        self,
        filename: str,
        front_matter: str,
        current_year: int,
        recency_years: int = 3,
    ) -> Tuple[bool, Optional[int], bool]:
        """Classifies document authority and publication recency once at ingestion time."""
        pass

    @abc.abstractmethod
    def filter_relevant_chunks(
        self,
        query: str,
        chunks: List[Chunk],
        batch_size: int = 10,
        max_keep: int = 15,
    ) -> List[Chunk]:
        """Batched Stage-1 relevance gate eliminating language-dependent cosine cutoffs."""
        pass

    @abc.abstractmethod
    def detect_conflicts(self, query: str, chunks: List[Chunk]) -> TriageReport:
        """Single-call Stage-2 conflict detection and cross-document semantic deduplication."""
        pass
```

### 5. Synthesis & Inference Engine
```python
class ISynthesisEngine(abc.ABC):
     @abc.abstractmethod
    def generate_embedding(self, text: str) -> np.ndarray:
         """Generates embedding vector for a given text segment."""
        pass

     @abc.abstractmethod
    def synthesize(
        self,
        query: str,
        chunks: List[Chunk],
        triage_report: Optional[TriageReport] = None,
    ) -> SynthesisResult:
         """Constructs prompt, requests LLM synthesis, and parses the multi-perspective result."""
        pass
```

---

## Workflow / Pipelines

### Ingestion & Synchronization Pipeline (Watcher Thread & Startup Reconciliation)
1. **Event Received:** `DirectoryWatcher` (recursive, debounced) receives create, modify, move/rename, or delete events. Moves translate into a delete of `src_path` plus ingestion of `dest_path`.
2. **Thread-Safe Change Detection (`IndexSyncManager`):** Computes a streaming MD5 checksum and skips unchanged files; on startup, `JWRAGApp._reconcile_repository()` migrates legacy relative paths, purges removed files, and seeds known hashes via `watcher.seed_hash()`.
3. **Delete Sequence:** Deletes chunks and the `documents` row for the canonical resolved `filepath` inside a transaction (`PRAGMA foreign_keys = ON` + explicit chunk cleanup) and invalidates the in-memory vector cache.
4. **Insert / Update Sequence (`DocumentIngester`):**
    - Derives a stable `doc_id = SHA-256(resolved filepath)` (preventing update orphans and duplicate-content PK collisions).
    - Parses segments and location markers via `IDocumentParser`.
    - Classifies document authority and recency **once** via `ITriageEngine.classify_document()` on filename + front matter.
    - Groups paragraphs into contextual 1,024-char overlapping chunks via `TextChunker.create_chunks_from_segments()`.
    - Generates embeddings via `ISynthesisEngine.generate_embedding()`.
    - Upserts `DocumentMetadata` and `Chunk` rows transactionally using streaming `executemany` and invalidates the search matrix cache.

### Query & Synthesis Pipeline (TUI Thread)
1. **Query Entry:** User inputs a query via TUI.
2. **Embedding:** System generates the query vector via `ISynthesisEngine.generate_embedding()`.
3. **Top-50 Vector Recall:**
    - Vectorized cosine similarity over cached normalized float32 matrices (`SQLiteVectorStore`).
    - Returns top-50 candidates without hardcoded `min_similarity`.
4. **Deterministic Pre-Pruning & Stage-1 System-1 Relevance Gate:**
    - Collapse adjacent neighbor chunks (`abs(chunk_index_diff) <= 1` in same doc) and apply a soft per-doc cap (`6`).
    - Run batched System-1 relevance gating (`strands-decider:2b-mlx-bf16`) to drop irrelevant noise (keeping up to `15` relevant passages).
5. **Cross-Doc Balancing, Binary Precedence & Stage-2 Conflict Detection:**
    - Balance surviving passages across distinct documents (max 2 per doc, up to 10 total) and attach binary precedence labels (`Authority+Recency > Authority > Recency > Standard`).
    - Run a single System-1 conflict-detection & semantic-dedup call producing a `TriageReport`.
6. **Stage-3 System-2 Synthesis Request:**
    - Assemble context blocks prefixed with `[Document, Markers, Precedence]` and inject detected conflicts.
    - Call System-2 LLM (`OllamaSynthesisEngine` or sanitized `CloudSynthesisEngine`) with multi-stage JSON recovery and reference filename grounding.
7. **TUI Output Formatting:**
    - Display query, detected conflicts/tensions (if any), synthesized perspectives, and standalone `References` rendered with standard typographic diacritics:
      - `part`: `Part {val}`
      - `chapter`: `Ch. {val}`
      - `article`: `Art. {val}`
      - `section` / `clause`: `§ {val}`
      - `page`: `p. {val}` (or Roman numerals `p. iv`)
      - `paragraph`: `¶ {val}`
      - Example format: `- policy.pdf (Ch. 2, § 1.3, p. 14, ¶ 3)`

### 5. LLM Response Parsing & Retry-Fallback Mechanism
To mitigate LLM output formatting drift and ensure robust JSON extraction, the Synthesis Engine must implement a strict multi-stage parsing pipeline with automatic retries:
1. **Direct Parse:** Attempt `json.loads()` on the raw response string.
2. **Markdown Fence Stripping:** If direct parse fails, strip surrounding ````json ... ```` or ```` ... ```` blocks and retry `json.loads()`.
3. **Regex Extraction:** If stripping fails, use a regex pattern (`r'(\{.*\})'`) to locate the first valid JSON object in the response string and parse it.
4. **Retry Loop:** If all extraction attempts fail, increment retry counter. Re-submit the request to Ollama with an appended system instruction: `"CRITICAL: Output ONLY raw JSON. Do not include markdown fences, explanations, or trailing text."` Max retries: 2.
5. **Hard Fallback:** If retries are exhausted, log the raw LLM output at `ERROR` level. Return a `SynthesisResult` with a single fallback option titled `"Parsing Failure"` containing a message: `"The model failed to generate valid structured output. Please try again or check logs."` Do not hallucinate or force partial data into the UI.

---

## Technology Stack

The project relies on a lightweight, local-first stack for Apple Silicon and desktop environments, with optional PII-scrubbed cloud API support.

- **Programming Language:** Python 3.12–3.13 (`>=3.12,<3.14` for prebuilt `spacy` wheels)
- **Environment & Dependency Runner:** `uv` (`pyproject.toml`, CLI entrypoint `jwrag = "jwrag.main:run"`)
- **Directory Watching:** `watchdog` (recursive, debounced platform event mapping)
- **Database Engine:** `sqlite3` (WAL mode, `PRAGMA foreign_keys = ON`, `busy_timeout`)
- **Numerical Processing:** `numpy` (cached normalized float32 matrix BLAS cosine similarity)
- **PDF Extraction:** `pypdf` (pure-Python PDF reader)
- **Local LLM Provider:** Ollama (`qwen3-embedding:4b`, `strands-decider:2b-mlx-bf16`, `gemma4:26b-mlx`) via `httpx`
- **Optional Cloud & PII Sanitization:** `openai` SDK behind `presidio-analyzer`, `presidio-anonymizer`, and `spacy`
- **Configuration, Progress & Logging:** `python-dotenv`, `tqdm`, `loguru`
- **Testing Framework:** `pytest` & `pytest-mock`

---

## Trade-offs & Decisions

1. **SQLite + Cached NumPy BLAS Matrix vs. ChromaDB/FAISS:**
    - *Decision:* Store embeddings as SQLite BLOBs with an in-memory per-dimension normalized float32 matrix cache invalidated on write / `PRAGMA data_version`.
    - *Rationale:* Avoids brittle native vector-DB builds on Apple Silicon, guarantees transactional consistency with `PRAGMA foreign_keys = ON` + WAL, and achieves `<1 ms` warm search on 5k–10k chunks.
2. **Local Ollama vs. In-Process Llama.cpp / Transformers:**
    - *Decision:* Call a local Ollama daemon via `httpx`.
    - *Rationale:* Native Apple Silicon Metal / MLX support and unified model lifecycle without heavy Python PyTorch/C++ build dependencies.
3. **Dual-Process Funnel (System-1 Triage → System-2 Synthesis) vs. Hardcoded `min_similarity`:**
    - *Decision:* Retrieve Top-50 without a static cosine cutoff, prune neighbors deterministically, run batched System-1 relevance gating (`strands-decider:2b-mlx-bf16`), balance across documents, run single-call System-1 conflict detection, then invoke System-2 synthesis.
    - *Rationale:* Cosine thresholds break across languages and embedding models; a 2B decider excels on ~10-item discrete relevance batches and 8–10 chunk conflict detection while warming weights once per query.
4. **Simple Binary Precedence vs. Tunable Float Weights (`w_sim`, `w_auth`, `w_rec`, `λ`):**
    - *Decision:* Use a 4-tier binary hierarchy (`Authority+Recency > Authority > Recency > Standard`, classified once at ingestion) plus deterministic `document_id`/`chunk_index` neighbor suppression and per-document quotas.
    - *Rationale:* Zero user-facing hyperparameter tuning, predictable legal/policy precedence semantics (newer binding rules supersede older ones; informal memos never override binding rules), and microsecond deterministic pruning.
5. **Canonical Path-Derived `doc_id` vs. Content Hash Primary Key:**
    - *Decision:* Use `SHA-256(resolved filepath)` as `documents.id` and reserve MD5 `file_hash` strictly for change detection.
    - *Rationale:* Prevents duplicate-content files at different paths from colliding and prevents edits from leaving orphaned chunks under stale hash IDs.
6. **Shared-Namespace Presidio Sanitization (`anonymize_many`) for Cloud Mode:**
    - *Decision:* Scrub context, query, and conflict descriptions in a single shared placeholder namespace and share one `DataSanitizer` across `CloudSynthesisEngine` and `CloudTriageEngine`.
    - *Rationale:* Prevents `<PERSON_1>` collisions between context and query, preserves entity co-reference for the cloud LLM, and avoids loading SpaCy twice into memory.

---

## Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Ollama Service Offline** | Critical. Prevents indexing, triage, and synthesis in Local Mode. | `OllamaSynthesisEngine.check_health()` verifies `/api/tags` on startup and logs a clear warning/failure. |
| **Ollama Model Swapping (3 Models)** | High. Evicting a 26B+ System-2 model to load System-1 adds 5–15s latency. | Keep System-1 compact (`strands-decider:2b-mlx-bf16`, ~4 GB) and recommend `OLLAMA_MAX_LOADED_MODELS=3`. |
| **Data Egress / PII Leakage** | Critical. Sensitive document leak. | Socket-blocking air-gap test in `tests/test_integration_and_airgap.py` verifies zero non-localhost egress in Local Mode; `anonymize_many` tests verify PII scrubbing across triage and synthesis in Cloud Mode. |
| **Embedding Dimension Mismatch** | Medium. Switching embedding models on an existing DB breaks `np.dot`. | `SQLiteVectorStore` partitions cache by dimension and logs a clear warning instead of crashing; document DB rebuild in `README.md`. |
| **Resource Contention / SQLite Locking** | High. Watcher thread writes while TUI queries. | Debounced watcher events, SQLite WAL mode + `busy_timeout = 5000`, thread-safe `IndexSyncManager`. |
| **PDF Extraction Failures** | Medium. Scanned or corrupted PDFs. | Defensive validation with `loguru` warnings; strictly requires searchable PDFs. |
| **LLM Output Formatting Drift** | Medium. Invalid JSON breaks structured output. | Multi-stage JSON extraction + escalated retry prompt (`CRITICAL: Output ONLY raw JSON`) + hard fallback + filename grounding. |
