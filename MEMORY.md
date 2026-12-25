# MEMORY.md: JWRAG Context & State

### 1. Core Purpose & Intent
JWRAG is a 100% localized, air-gapped decision support system that watches a local directory of sensitive documents and securely indexes them. Rather than returning flat answers, it synthesizes multi-perspective analytical options (alternative judgments) grounded in verifiable file citations, with absolute guarantees of zero data egress.

### 2. Active Context Pointer & Sub-Files
**AI Directive**: Start with **`AGENTS.md`** for a concise module map, commands, and invariants. Refer to contract files as needed:
- **`AGENTS.md`**: Fast onboarding guide, module map, invariants, and test commands.
- **`SPEC.md`**: Full technical architecture, SQLite schema, dual-process pipeline, and interfaces.
- **`PRD.md`**: Problem statement, user requirements, and acceptance criteria.
- **`INSTRUCTIONS.md`**: Development workflow rules (CLI-exclusive, TDD, SDD, branching).
- **`TODO.md`**: Active task tracker.

### 3. Project Guardrails & Architectural Constraints
*        **Privacy Modes**: Default **Local Mode** is 100% air-gapped (zero non-localhost egress via local Ollama). Optional **Cloud Mode** scrubs PII locally via Microsoft Presidio (`anonymize_many`) before any external API call.
*        **Tech Stack**: Python 3.12–3.13 (`>=3.12,<3.14`), `uv`, SQLite (WAL + FK cascade) + NumPy (cached BLAS cosine search), `pypdf`, `watchdog`, Presidio/SpaCy, and Ollama (`qwen3-embedding:4b`, `strands-decider:2b-mlx-bf16`, `gemma4:26b-mlx`).
*        **Prohibited Tech**: Monolithic environments (Conda/Docker) and heavy standalone vector DB daemons (ChromaDB/FAISS).
*        **Strict Methodologies**: TDD-first (RED-GREEN-Refactor) and Spec-Driven (`SPEC.md`).
*        **Non-Goals (Out of Scope)**: Cloud storage sync (S3/Drive), multi-user/RBAC, and OCR for image-based PDFs.

#### Key Architectural Decisions
*        **Dynamic Location Markers Abstraction**: Rather than hardcoding structural identifiers (like `page` or `paragraph`), the system stores a generic `markers` dictionary in chunk metadata and `Reference` DTOs. This allows the parsers, prompt context, and TUI to dynamically extract and render any location identifier (chapter, section, clause) without schema changes.
*        **Detailed Judgment References**: To ensure highly accurate and verifiable citations, context chunks are prefixed with metadata (document name, and dynamic location markers). The LLM is explicitly prompted to use these prefixes to generate detailed, structured citations in the JSON output, shifting the responsibility of reference tracking directly to the synthesis engine.
*        **Dual-Process Judgment-Weighted Retrieval (System-1 → System-2)**: Replaces brittle language-dependent cosine cutoffs with a 3-stage funnel: Top-50 vectorized recall → deterministic neighbor-chunk collapse & soft per-doc cap → Stage-1 batched System-1 relevance gating (`strands-decider:2b-mlx-bf16` / `gpt-4o-mini`) → deterministic cross-document balancing & binary precedence tagging (`Authority+Recency > Authority > Recency > Standard`, classified once at ingestion time) → Stage-2 single-call System-1 conflict detection & semantic dedup → Stage-3 conflict- and precedence-aware System-2 synthesis.
*        **Data Security & Untracked Documents**: To guarantee zero data egress and prevent sensitive file leaks, all test or real files in `documents/` are strictly excluded from version control via `.gitignore`. If sensitive files are accidentally pushed, git history is rewritten and purged using `git-filter-repo` before force-pushing.

### 4. Running Checklist & Active Task Tracker
*Current Status: Phase 16 Complete. Implemented Dual-Process Judgment-Weighted Retrieval & Synthesis (Top-50 recall → deterministic neighbor pruning → batched System-1 relevance gate → cross-doc balancing + binary precedence → System-1 conflict detection → System-2 synthesis & TUI conflict display).*

*        [x] **Phase 1: Project Setup**: `uv` init, `pyproject.toml`, and dependencies installation (`watchdog`, `pypdf`, `httpx`, `pytest`).
*        [x] **Phase 2: Database & Core DTOs (TDD)**: Implement `dataclasses` and `SQLiteVectorStore`.
*        [x] **Phase 3: Parsing & Chunking (TDD)**: Build `IDocumentParser` for text/markdown/pdf and text chunker.
*        [x] **Phase 4: Synthesis Engine (TDD)**: Build local Ollama API wrappers for embeddings and LLM multi-perspective synthesis with strict JSON parsing.
*        [x] **Phase 5: Directory Sync (TDD)**: Build `watchdog` integration and `IndexSyncManager`.
*        [x] **Phase 6: Terminal UI (TUI)**: Build and integrate the CLI interface.
*        [x] **Phase 7: Final Pipeline Integration**: Replace stubs in `main.py` to fully connect event handlers and search pipeline.
*        [x] **Phase 8: Cloud Integration**: Build and integrate `CloudSynthesisEngine` and Data Sanitizer.
*        [x] **Phase 9: Detailed Judgment References**: Update DTOs, parsers, context prefixing, and TUI formatting (TDD).
*        [x] **Phase 10: Dynamic Location Markers**: Replaced flat page/paragraph fields with a generic `markers` dict across DTOs, parsers, prompt schema, and TUI.
*        [x] **Phase 11: PDF Page Labels Alignment**: Update `PdfParser` to extract native `pypdf` page labels (e.g. Roman numerals) for citation alignment.
*        [x] **Phase 12: Heuristic PDF Page Parsing**: Implemented regex fallback to extract physical printed page numbers directly from page headers/footers when metadata is missing.
*        [x] **Phase 13: Index-Based Page Calibration**: Implemented a dynamic algorithm to scan the document's subject index, sample terms, and calculate an absolute-to-printed page offset via substring search consensus.
*        [x] **Phase 14: Diacritic Citations and Front-Matter Page Calibration**: Validate `/PageLabels` catalog presence, apply Roman numeral offsets for front-matter/publisher pages, extract chapter/section headings, and render diacritics (`¶`, `§`, `p.`, `Ch.`) in TUI.
*        [x] **Phase 15: Multi-Discipline Generalization, Bug Fixes & Performance Hardening**: Removed organization-specific references from codebase and branch git history; fixed SQLite FK cascade, path-derived `doc_id`, dimension-mismatch handling, cloud citation parity, sanitizer placeholder collisions, retry escalation, watcher interface/move/debounce support, contextual paragraph grouping in chunker, and vectorized cached cosine search.
*        [x] **Phase 16: Dual-Process Judgment-Weighted Retrieval & Synthesis**: Added binary precedence DTOs/SQLite schema migration, deterministic `JudgmentRetriever` (neighbor collapse, cross-doc balancing, precedence ordering), `OllamaTriageEngine` (`strands-decider:2b-mlx-bf16`) & PII-sanitized `CloudTriageEngine`, conflict- & precedence-aware System-2 synthesis and TUI conflict rendering, and end-to-end 3-stage pipeline wiring in `main.py`.

### 5. Persistent Scratchpad / Error Log
*(Use this space to track active blockages, temporary configurations, or recurring errors across sessions)*

*        *No active errors or scratchpad notes.*
