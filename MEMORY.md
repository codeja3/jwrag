# MEMORY.md: JWRAG Context & State

### 1. Core Purpose & Intent
JWRAG (Judgment-Weighted Retrieval-Augmented Generation) is a multi-discipline, local-first decision-support system that recursively watches and indexes sensitive local documents (`.txt`, `.md`, searchable `.pdf`). Rather than returning flat single-answer QA, it runs a dual-process retrieval and synthesis pipeline (fast System-1 triage → heavy System-2 synthesis) that balances sources across documents, applies binary source precedence (`Authority+Recency > Authority > Recency > Standard`), surfaces genuine conflicts, and grounds multi-perspective options in verifiable typographic citations—100% air-gapped in default Local Mode, or behind local Presidio PII scrubbing in optional Cloud Mode.

### 2. Active Context Pointer & Sub-Files
**AI Directive**: Start with **`AGENTS.md`** for a concise module map, commands, and invariants. Refer to contract files as needed:
- **`AGENTS.md`**: Fast onboarding guide, module map, invariants, and test commands.
- **`SPEC.md`**: Full technical architecture, SQLite schema, dual-process pipeline, and interfaces.
- **`PRD.md`**: Problem statement, user requirements, and acceptance criteria.
- **`INSTRUCTIONS.md`**: Development workflow rules (CLI-exclusive, TDD, SDD, branching).
- **`TODO.md`**: Active task tracker and backlog.

### 3. Project Guardrails & Architectural Constraints
* **Privacy Modes**: Default **Local Mode** (`JWRAG_ENGINE=local`) is 100% air-gapped (zero non-localhost egress via local Ollama, verified by socket-blocking tests). Optional **Cloud Mode** (`JWRAG_ENGINE=cloud`) scrubs PII locally via Microsoft Presidio (`DataSanitizer.anonymize_many`) before any external API call.
* **Tech Stack**: Python 3.12–3.13 (`>=3.12,<3.14`), `uv`, SQLite (WAL + FK cascade) + NumPy (cached BLAS cosine search), `pypdf`, `watchdog`, Presidio/SpaCy, and Ollama (`qwen3-embedding:4b`, `strands-decider:2b-mlx-bf16`, `gemma4:26b-mlx`).
* **Prohibited Tech**: Monolithic environments (Conda/Docker) and standalone vector DB daemons (ChromaDB/FAISS).
* **Strict Methodologies**: TDD-first (RED-GREEN-Refactor) and Spec-Driven (`SPEC.md`).
* **Non-Goals (Out of Scope)**: Cloud storage sync (S3/Drive), multi-user/RBAC, and OCR for image-based PDFs.

### 4. Architectural Decision Log (ADRs)

| ID | Phase | Decision | Rationale & Impact | Key Modules |
|---|---|---|---|---|
| **ADR-01** | 9–14 | **Dynamic Location Markers & Typographic Diacritics** | Store citations as a flexible `markers: Dict[str, str]` (`part`, `chapter`, `article`, `section`, `clause`, `page`, `paragraph`) with 4-tier PDF page calibration (native `/PageLabels` → subject-index consensus / front-matter Roman numerals → header/footer heuristic → 1-indexed) rendered with `Part`, `Ch.`, `Art.`, `§`, `p.`, `¶`. Avoids schema migrations across disciplines. | `parsers.py`, `models.py`, `cli.py` |
| **ADR-02** | 9–15 | **Grounded Citation Prefixing & Hallucination Filtering** | Prefix every context chunk with `[Document, Markers, Precedence]` and validate LLM-returned reference filenames against retrieved chunks inside `BaseSynthesisEngine`, preserving chunk `markers` in fallback references. Prevents hallucinated source names. | `synthesis_base.py`, `main.py` |
| **ADR-03** | 15 | **Path-Derived `doc_id`, SQLite FK/WAL & Cached BLAS Matrix Search** | Replaced `doc_id = file_hash` (which caused update orphans and duplicate-file PK collisions) with `SHA-256(resolved filepath)`; enabled `PRAGMA foreign_keys = ON`, WAL mode, `busy_timeout = 5000`, and per-dimension normalized float32 matrix caching (invalidated on write / `PRAGMA data_version`). Cut 5k-chunk warm search from 107.8 ms → 0.26 ms (415× faster) and gracefully skips dimension mismatches. | `vector_store.py`, `main.py` |
| **ADR-04** | 15 | **Contextual Paragraph Grouping (`create_chunks_from_segments`)** | Per-paragraph ingestion previously bypassed `TextChunker`'s 1,024-char window and 200-char overlap. Grouping consecutive short paragraphs within the same structural boundary `(page, part, chapter, article, section)` restores multi-paragraph context while emitting accurate paragraph ranges (`¶ 1-3`). | `chunker.py`, `parsers.py` |
| **ADR-05** | 15 | **Shared-Namespace Presidio PII Scrubbing & Full Cloud Parity** | Unified `OllamaSynthesisEngine` and `CloudSynthesisEngine` behind `BaseSynthesisEngine` (restoring citation markers, retry escalation, and grounding in Cloud Mode). Added `DataSanitizer.anonymize_many()` with a single shared placeholder namespace across context, query, and conflict summaries to eliminate `<PERSON_1>` collisions, and shared one `DataSanitizer` instance between `CloudSynthesisEngine` and `CloudTriageEngine` to avoid double-loading SpaCy. | `sanitizer.py`, `synthesis_base.py`, `cloud_client.py`, `triage.py` |
| **ADR-06** | 15 | **Multi-Discipline Generalization & Sensitive Data Hygiene** | Removed all corpus/organization-specific strings from parsers, tests, and branch git history; generalized front-matter and structural heading patterns across legal, medical, engineering, financial, academic, and operational documents. Untracked `documents/`, `.env`, and `jwrag_index.db` via `.gitignore`; pinned Python `>=3.12,<3.14` for prebuilt `spacy` wheels; extracted `DocumentIngester` for SRP. | `parsers.py`, `main.py`, `pyproject.toml`, `AGENTS.md` |
| **ADR-07** | 16 | **Dual-Process Funnel (System-1 Triage → System-2 Synthesis)** | Replaced brittle, language-dependent `min_similarity` cutoffs with Top-50 vectorized recall → deterministic pre-pruning → batched Stage-1 System-1 relevance gating (`strands-decider:2b-mlx-bf16` / `gemini-decision-2`, batches of ~10 with query-first prompts for KV cache reuse) → deterministic balancing → single-call Stage-2 System-1 conflict detection & semantic dedup → Stage-3 System-2 synthesis. Keeps the 2B decider in its discrete-classification sweet spot while warming it once per query. | `triage.py`, `main.py`, `clients.py`, `cloud_client.py` |
| **ADR-08** | 16 | **Binary Source Precedence Over Tunable Float Weights** | Classify each document **once at ingestion time** into `is_authoritative` and `is_recent` (derived from `publication_year` within `JWRAG_RECENCY_YEARS`) persisted via idempotent SQLite schema migration. Applies a strict 4-tier rule (`Authority+Recency (3) > Authority (2) > Recency (1) > Standard (0)`) with zero floating-point weights to tune. | `models.py`, `vector_store.py`, `triage.py`, `retriever.py` |
| **ADR-09** | 16 | **Deterministic Zero-`λ` Neighbor Suppression & Cross-Doc Balancing** | Implemented `JudgmentRetriever.collapse_neighbor_chunks()` (suppressing adjacent `chunk_index` within the same `document_id` + soft per-doc cap) and `balance_and_tag_precedence()` (round-robin per-doc quota with single-document backfill) in pure Python (`<0.1 ms`) instead of repeated LLM calls or `λ`-MMR hyperparameters. | `retriever.py` |

### 5. Running Checklist & Active Task Tracker
*Current Status: Phase 16 & Contract Sync Complete on `main` (86/86 tests passing).*

* [x] **Phases 1–7**: Core scaffold, DTOs, SQLite + NumPy store, parsers, chunker, Ollama synthesis engine, `watchdog` sync, TUI, and pipeline wiring.
* [x] **Phase 8**: Cloud mode (`CloudSynthesisEngine`) with Presidio `DataSanitizer` and `.env` routing.
* [x] **Phases 9–14**: Dynamic `markers` abstraction, `/PageLabels` check, heuristic & index-calibrated PDF page offsets, Roman-numeral front matter, structural headings, printed paragraphs, and typographic diacritics.
* [x] **Phase 15**: Multi-discipline generalization (scrubbed org references from code & branch history), SQLite FK/WAL/path-`doc_id` fixes, cached BLAS matrix search, contextual chunking, `BaseSynthesisEngine` + cloud parity + `anonymize_many`, `IDirectoryWatcher` + `DocumentIngester` refactor, and air-gap integration tests.
* [x] **Phase 16**: Dual-process Judgment-Weighted Retrieval & Synthesis (`JudgmentRetriever`, `OllamaTriageEngine` / `CloudTriageEngine`, binary precedence DB migration, conflict-aware System-2 synthesis & TUI conflict display, full `main.py` wiring).
* [x] **Ergonomics & Contract Sync**: Added `AGENTS.md` and `.env.example`, removed stale `Modelfile`, synchronized `PRD.md`, `SPEC.md`, `INSTRUCTIONS.md`, `MEMORY.md`, `TODO.md`, and `README.md`.

### 6. Persistent Scratchpad / Error Log
*(Track active blockages, temporary configurations, or recurring workarounds across sessions)*

* **Local Ollama 3-Model Memory Note:** When running embedding (`qwen3-embedding:4b`), System-1 triage (`strands-decider:2b-mlx-bf16`), and System-2 synthesis (`gemma4:26b-mlx`) locally, set `OLLAMA_MAX_LOADED_MODELS=3` if unified RAM permits to avoid model eviction/reload latency between stages.
