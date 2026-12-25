# JWRAG Technical Specifications

## System Overview

JWRAG (Judgment-Weighted Retrieval-Augmented Generation) is a 100% localized, air-gapped decision support system that reads, watches, and indexes sensitive text documents (.txt, .md, searchable .pdf) from a local raw document directory. It provides a secure, private interface through which users can query their repository and receive multi-perspective synthesized analysis (alternative judgments) instead of a single, flat answer, accompanied by strict, verifiable citations.

The core value proposition of JWRAG includes:
1. **Absolute Privacy:** Zero data egress. Embeddings, database indices, parser pipelines, and Large Language Model (LLM) inference run exclusively on the local machine (using a local Ollama server).
2. **Automated Synchronization:** Background directory watching automatically detects when files are created, modified, or deleted and reflects these changes in the index instantly without requiring a system restart.
3. **Multi-Perspective Synthesis ("Exercise Judgment" Engine):** Rather than standard QA retrieving a single fact, JWRAG aggregates document context and uses the LLM to output at least two distinct, contrasting options or lines of reasoning (e.g., Option A: Conservative/Compliance-first, Option B: Progressive/Efficiency-first).
4. **Verifiable References:** Explicit file citations appended to every response, pointing back directly to the source documents.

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

To maintain a strict offline, air-gapped status, JWRAG utilizes local embedding and LLM inference models via a local Ollama server interface.

### 1. Local Embedding Model
- **Model:** `qwen3-embedding:4b` or `bge-me:latest` defined through parametrization.
- **Dimension:** 2048 dimensions.
- **Integration:** Embeddings are requested via Ollama's local HTTP API `/api/embeddings` or `/api/embed`.
- **Retrieval:** Cosine similarity calculation is implemented locally in Python using `numpy` over the fetched embeddings BLOBs from the SQLite database.

### 2. Context Ingestion & Chunking
- **Text & Markdown Parsing:** 
   - Standard text (`.txt`) and Markdown (`.md`) files are read as raw UTF-8.
   - Scans text line-by-line for structural chapter/section headings (e.g. `^#+\s+(?:Chapter|Section)\s+.*`, `^Chapter\s+([0-9IVXLCDM]+)`, `^§\s*([0-9.]+)`) to track active `chapter` and `section` markers for subsequent paragraphs.
- **Searchable PDF Parsing:** 
   - Parsed using `pypdf` to extract raw text blocks page-by-page.
   - **Page Label & Publisher Offset Calibration:**
     - Explicitly checks whether a true `/PageLabels` dictionary exists in the PDF root catalog (`reader.root_object.get("/PageLabels")` or `reader.trailer["/Root"]`). If absent, ignores default synthetic sequential numbers.
     - Runs index-based calibration and header/footer physical page detection to determine body page offset $K$.
     - Pages $0 \dots K-1$ (publisher/front matter) receive Roman numerals (`i`, `ii`, `iii`, etc.), while body pages start at physical printed page `1`.
   - **Chapter & Section Extraction:**
     - Scans extracted text on each page for chapter headers (`Chapter \d+`, `CHAPTER [IVXLCDM]+`, `§ \d+`, `Section \d+`) to track the current chapter/section in chunk metadata.
- **Chunking Strategy:** 
   - Chunk Size: 1,024 characters (approx. 250–300 tokens). 
   - Recommended Overlap: 150–200 characters (approx. 15–20%). 
   - Separators: Maintain the hierarchy ["\n\n", "\n", ". ", " ", ""] to prioritize splitting at paragraphs and sentences before forcing a character count cut. 
- **Metadata Tagging:** Each chunk is tagged with its source file path, name, hash, and dynamically extracted positional markers (e.g., `chapter`, `page`, `paragraph`, `section`).

### 3. Dual-Process Judgment-Weighted Pipeline (System-1 Triage → System-2 Synthesis)

To eliminate brittle language-dependent cosine thresholds (`min_similarity`) and avoid one-sided context windows, JWRAG uses a fast **System-1 triage model** (`JWRAG_TRIAGE_MODEL`, local default: `strands-decider:2b-mlx-bf16`; cloud default: `gpt-4o-mini`) alongside deterministic metadata rules before invoking the heavier **System-2 synthesis model** (`JWRAG_SYNTHESIS_MODEL`, local default: `gemma4:26b-mlx`).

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

### 4. Judgment Synthesis (LLM)
- **Model:** Local Ollama model configured via `JWRAG_SYNTHESIS_MODEL` (default `gemma4:26b-mlx`) or Cloud API via `CloudSynthesisEngine` (with local Presidio PII scrubbing).
- **Prompt Architecture:** The synthesis prompt directs the LLM to structure its output into distinct judgment perspectives.

```
You are JWRAG (Judgement Weighted RAG), a local multi-perspective decision-support engine. 
Analyze the provided document context below to answer the user's query.

INSTRUCTIONS:
1. Provide at least two distinct, non-identical judgment options or perspectives (e.g. Option A: Conservative, Option B: Progressive).
2. For each option, specify:
    - A descriptive Title.
    - Detailed Reasoning based on the text.
    - Key Conclusions or actions.
3. Reference ONLY the provided context. If the context does not contain enough information, explain that.
4. Format your output strictly in JSON according to this structure:
{
   "options": [
     {
       "title": "Option Title",
       "reasoning": "Detailed justification...",
       "conclusions": ["Conclusion 1", "Conclusion 2"]
     }
   ],
   "references": [
     {
       "filename": "document_name.pdf",
       "markers": {
         "chapter": "2",
         "page": "12",
         "paragraph": "3"
       }
     }
   ]
}
5. Populate the `references` array using the metadata provided in the CONTEXT blocks. Include the document name and any location markers (e.g., chapter, page, paragraph) for each cited source.

---
CONTEXT:
(Each chunk will be prefixed with [Document: {filename}, Markers: {markers}])
{context_text}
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

### Ingestion & Synchronization Pipeline (Watcher Thread)
1. **Event Received:** The `DirectoryWatcher` fires an event (e.g., file modified `/Data/Raw/policy.pdf`).
2. **Readiness Check:** The synchronizer checks file existence and computes the file hash.
3. **Change Detection:**
    - Query DB for existing document metadata at this path.
    - If document exists and file hash matches stored hash, terminate workflow (no-op).
    - If document exists and hash differs, execute Delete-then-Insert sequence.
    - If document is new, execute Insert sequence.
4. **Delete Sequence:**
    - Execute SQLite query `DELETE FROM documents WHERE filepath = ?` (foreign keys purge chunks cascade).
5. **Insert Sequence:**
    - Parse document pages utilizing `IDocumentParser`.
    - Chunk text into standard dimensions.
    - Generate embeddings for each chunk via `ISynthesisEngine.generate_embedding()`.
    - Write new `DocumentMetadata` and `Chunk` records to the SQLite tables inside a transaction block.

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

The project relies on a lightweight, performant, and 100% offline stack for Apple Silicon and local desktop environments.

- **Programming Language:** Python 3.12+
- **Environment & Dependency Runner:** `uv` (pip, pyproject.toml)
- **Directory Watching:** `watchdog` (native platform event mapping)
- **Database Engine:** `sqlite3` (built-in SQLite standard library)
- **Numerical Processing:** `numpy` (fast cosine similarity calculations)
- **PDF Extraction:** `pypdf` (pure-python PDF reader)
- **Local Server LLM Provider:** Ollama (requires Ollama to be installed and running locally)
- **HTTP Client (Local host requests):** `httpx` (async/sync HTTP calls to Ollama local daemon)
- **Logging Layer:** `loguru` (structured, readable log output)
- **Testing Framework:** `pytest` (using pytest-mock for mocking Ollama and file APIs)

---

## Trade-offs & Decisions

1. **SQLite + NumPy vs. ChromaDB/FAISS:**
    - *Decision:* Build vector search natively using SQLite BLOB storage and NumPy.
    - *Rationale:* chroma-hnsw and FAISS require binary compilation on Apple Silicon which frequently fails or breaks during env setups. SQLite handles structural metadata and transactions flawlessly. NumPy handles cosine similarity across thousands of vectors in under 10ms, eliminating the need for standalone vector database processes.
2. **Local Ollama vs. Local Transformers/Llama.cpp Python Bindings:**
    - *Decision:* Call a running Ollama daemon via local HTTP APIs.
    - *Rationale:* Setting up metal-accelerated llama-cpp-python can be highly platform-dependent and brittle to compile. Ollama natively leverages Apple Silicon GPU (Metal) or Nvidia GPU, providing a robust background model manager that is simple to run offline.
3. **Ollama Embeddings vs. SentenceTransformers:**
    - *Decision:* Use Ollama's embedding API.
    - *Rationale:* Keeps model execution unified within Ollama's runtime environment, avoiding additional RAM usage from running separate Python PyTorch models concurrently.

---

## Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Ollama Service Offline** | Critical. Prevents both indexing (embeddings) and query synthesis. | Add startup check. The system must verify connection to Ollama (`/api/tags` or health endpoint) during initialization and fail-fast with a clear startup error message. |
| **Data Egress Violation** | Critical. Data leak of sensitive files. | Implement absolute isolation tests in `pytest`. Mock/block any attempts to resolve non-localhost IP addresses. The pipeline is designed around 100% offline libraries. |
| **Resource Contention on Apple Silicon** | High. Large indexing operations or long queries lock CPU/GPU, freezing the user's workflow. | Debounce file watcher events (wait for write inactivity before ingestion). Process indexing tasks asynchronously or in chunks, keeping chunk creation operations sequential. |
| **PDF Extraction Failures** | Medium. Scanned PDFs, corrupted files, or complex columns outputting garbage. | Defensive text validation. Fall back gracefully if text is unreadable or empty; log warnings using `loguru` instead of hard crashes. Strictly require text-based searchable PDFs. |
| **LLM Output Formatting Drift** | Medium. LLM fails to output valid JSON, breaking TUI parser. | Implement system-prompt fallback. Parse with robust JSON extractors (regex patterns or JSON parsers looking for bounding `{}` characters). If formatting fails, request recovery or fallback to a standard text formatting wrapper. |
