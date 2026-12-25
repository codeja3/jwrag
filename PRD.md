# PRD: JWRAG

## Problem Statement
Professionals across **legal, medical, engineering, financial, academic, and operational** domains manage sensitive, complex document repositories and need a secure, private way to query them and synthesize multi-document insights. Mainstream cloud-only RAG tools introduce unacceptable data privacy risks for confidential material, while standard QA systems return flattened single answers based on unweighted top-K similarity—ignoring source authority, recency, cross-document balance, and genuine contradictions required for sound decision-making.

## Objectives and Success Metrics

**Objectives**:
* Deliver a **local-first, air-gapped** RAG environment (default Local Mode) that guarantees zero data egress, with an optional **PII-scrubbed Cloud Mode** (Microsoft Presidio) for frontier-model inference.
* Automate recursive repository management so creations, edits, moves/renames, and deletions are seamlessly reflected in the index without manual intervention.
* Provide a genuine **Judgment-Weighted** decision-support pipeline (dual-process System-1 triage → System-2 synthesis) that surfaces real conflicts, applies simple binary source precedence (`Authority+Recency > Authority > Recency > Standard`), and grounds every option in verifiable typographic citations.

**Success Metrics**:
* **Privacy Verification:** Zero non-localhost network requests triggered in Local Mode (verified via socket-blocking tests); zero raw PII transmitted in Cloud Mode (verified via shared-namespace anonymization tests across context, queries, and conflict summaries).
* **Synchronization Accuracy:** 100% of document creations, modifications, moves/renames, and deletions are reflected in both metadata and vector search results with zero orphaned chunks.
* **Judgment & Citation Compliance:** Qualified queries run through balanced multi-document retrieval, surface genuine conflicts/tensions when present (without fabricating disagreement when sources agree), respect binary precedence, and render un-hallucinated source citations with standard typographic diacritics (`Part`, `Ch.`, `Art.`, `§`, `p.` with Roman-numeral front-matter offsets, and `¶`).

## Scope (In / Out)

**In Scope**:
* Recursive, debounced monitoring of a local raw document directory (`.txt`, `.md`, searchable `.pdf`).
* Local SQLite + NumPy vector storage with fast cached cosine search.
* Dual-process retrieval & synthesis: ingestion-time authority/recency classification, Top-50 recall, deterministic neighbor collapse & cross-document balancing, System-1 relevance gating & conflict detection, and System-2 multi-perspective synthesis.
* Optional Cloud Mode behind local Microsoft Presidio PII scrubbing with full citation and triage parity.
* A lightweight Terminal User Interface (TUI) displaying queries, conflicts/tensions, options, and diacritic references.
* Strict Specification-Driven Development (SDD) and Test-Driven Development (TDD).

**Out of Scope**:
* Cloud storage integration (S3, Google Drive, etc.) or multi-user network access.
* Optical Character Recognition (OCR) for scanned images or non-selectable PDFs.
* Granular user access controls or Role-Based Access Control (RBAC).

## Users & Use Cases

**Primary User**: Practitioners across regulated or high-stakes disciplines working with sensitive, proprietary document collections who require private decision-making support.

**Use Cases**:
* **Real-Time Document Updates:** A user edits, renames, or deletes a local policy; the system detects the change automatically and updates or purges the index in the background with zero stale chunks.
* **Cross-Document Judgment Synthesis:** A user queries a complex scenario spanning a 400-page handbook and a 2-page recent amendment. JWRAG balances representation across both documents, flags the tension between them, applies binary precedence (`Authority+Recency` over older/informal material), and presents distinct analytical options grounded in the text.
* **Audit Trails:** A user reviews the detected conflicts and generated options and verifies every claim immediately via explicit terminal citations including filename, part/chapter/article/section (`Part`, `Ch.`, `Art.`, `§`), calibrated physical page (`p.`, offsetting front matter as `i, ii, ...`), and paragraph (`¶`).

## Requirements

### 1. Local Document Repository & Vector Database
* The system must operate exclusively within a user-defined local folder (`./documents`, recursively).
* The SQLite vector store, metadata, and embeddings must be initialized, written, and read entirely from the local machine (`jwrag_index.db`) with `PRAGMA foreign_keys = ON` and WAL mode.
* The system must support standard text-based formats (`.txt`, `.md`, and searchable `.pdf`) across multiple disciplines without hardcoded corpus-specific assumptions.

### 2. Automated Incremental Synchronization
* The pipeline must watch the document directory recursively with event debouncing.
* **New Files:** Automatically parsed, classified for binary authority/recency, contextually chunked, embedded, and indexed.
* **Modified Files:** Re-indexed cleanly using stable path-derived document IDs, purging all prior chunks so no stale data persists.
* **Moved / Renamed Files:** Treated as delete of the old path plus ingestion of the new path.
* **Deleted Files:** Corresponding document records and vector chunks must be completely purged from search results immediately.

### 3. Dual-Process "Judgment-Weighted" Engine
* Retrieval must pull high-recall candidates (Top-50) without brittle language-dependent cosine cutoffs, collapse adjacent neighbor chunks, filter noise via a fast System-1 relevance gate, balance passages across distinct documents, and tag binary source precedence (`Authority+Recency > Authority > Recency > Standard`).
* A single-call System-1 conflict-detection stage must identify genuine contradictions/exceptions and drop cross-document semantic duplicates.
* System-2 synthesis must output distinct analytical options grounded in the curated passages, explicit conflict map, and governing precedence—avoiding fabricated disagreement when sources agree.

### 4. Interactive Terminal UI (TUI)
* Straightforward interactive command-line environment launched via `uv run jwrag`.
* Outputs follow a clear layout: `--- Query ---`, `--- Conflicts & Tensions ---` (when genuine conflicts exist), `--- Options ---`, and `--- References ---` rendered with standard typographic diacritics (`Part`, `Ch.`, `Art.`, `§`, `p.`, `¶`).

### Constraints
* **Hardware & Environment:** Must execute natively on a local workstation (Python 3.12–3.13 via `uv`, no Conda/Docker) in air-gapped Local Mode by default, without requiring cloud API keys or internet access.
* **Methodology:** Architecture changes are locked in `SPEC.md` first; all features are built using strict TDD (RED → GREEN → Refactor) with granular commits.
* **Target Scale:** Repositories up to ~500 PDFs (~10,000 chunks).

## Acceptance Criteria
* Dropping, editing, renaming, or deleting a file in `./documents` updates the search index automatically without a restart, leaving zero orphaned or stale chunks.
* Queries spanning multiple documents return balanced, precedence-tagged context, surface genuine conflicts/tensions, and output distinct grounded judgment options.
* Every terminal response lists un-hallucinated filenames of referenced documents with calibrated location markers (`Part`, `Ch.`, `Art.`, `§`, `p.`, `¶`).
* Local Mode passes automated socket-blocking air-gap isolation tests, and Cloud Mode passes collision-free PII anonymization/de-anonymization tests across synthesis and triage.
