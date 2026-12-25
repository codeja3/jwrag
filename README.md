# JWRAG: Judgment-Weighted Retrieval-Augmented Generation

A multi-discipline, local-first decision-support RAG system that watches a local directory of sensitive documents, indexes them into SQLite, and synthesizes **multi-perspective analytical options** grounded in **conflict detection**, **binary source precedence**, and **verifiable typographic citations** (`Part`, `Ch.`, `Art.`, `§`, `p.`, `¶`)—with zero data egress in local mode and local PII scrubbing in cloud mode.

---

## 📖 Table of Contents
- [Overview](#overview)
- [Architecture & Core Principles](#architecture--core-principles)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Detailed Manual](#detailed-manual)
  - [1. Directory Synchronization & Ingestion Classification](#1-directory-synchronization--ingestion-classification)
  - [2. Dual-Process Judgment-Weighted Pipeline](#2-dual-process-judgment-weighted-pipeline)
  - [3. Interactive Querying (TUI)](#3-interactive-querying-tui)
  - [4. Data Privacy & Execution Modes](#4-data-privacy--execution-modes)
  - [5. Configuration & Customization](#5-configuration--customization)
- [Testing & Verification](#testing--verification)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Overview
JWRAG is built for practitioners across **legal, medical, engineering, financial, academic, and operational** domains who work with sensitive, complex document collections and need structured decision support rather than flattened single-answer QA.

**Key Capabilities:**
- **Dual-Process Judgment-Weighted Pipeline (System-1 → System-2):** Combines high-recall vectorized search (top-50) with deterministic neighbor pruning, cross-document balancing, binary precedence (`Authority+Recency > Authority > Recency > Standard`), and a fast System-1 triage model (`strands-decider:2b-mlx-bf16`) for relevance gating and conflict detection before invoking a heavy System-2 synthesis model.
- **Real-Time Recursive Directory Sync:** Watches `./documents` recursively with debouncing and handles file creation, edits, moves/renames, and deletions automatically.
- **High-Fidelity Multi-Discipline Citations:** Extracts structural markers (`Part`, `Chapter`, `Article`, `Section`/`§`, `Clause`, printed page labels with Roman-numeral front-matter offsets, and printed paragraph numbers) and renders them with standard typographic diacritics (`Ch. 2, § 1.3, p. 14, ¶ 3`).
- **Privacy by Design:** Runs 100% air-gapped via local Ollama by default, or optionally routes to OpenAI-compatible cloud models behind collision-free local Microsoft Presidio PII anonymization across both triage and synthesis.

---

## Architecture & Core Principles
JWRAG follows a modular, spec-driven architecture built with strict TDD (`PRD.md` → `SPEC.md` → `TODO.md`). It is organized into two pipelines: the **Directory Synchronization Pipeline** and the **Dual-Process Judgment-Weighted Query Pipeline**.

```mermaid
graph TD
    subgraph Synchronizer [Directory Synchronization Pipeline]
        Watch[Directory Watcher: watchdog] -->|Debounced Events| SyncMgr[Thread-Safe Sync Manager]
        SyncMgr -->|Hash Check| DBCheck{Is File Changed?}
        DBCheck -->|Yes| Parse[Multi-Discipline Parser: pypdf / txt / md]
        DBCheck -->|No / Skip| Idle[Idle / Skip]
        Parse -->|Segments + Markers| Chunk[Contextual Paragraph Chunker]
        Parse -->|Front Matter| Classify[System-1 Classifier: Authority & Recency]
        Chunk -->|Contextual Chunks| Embed[Embedding Engine: Local / Cloud]
        Embed -->|Dense Vectors| SQLite[(SQLite WAL DB: jwrag_index.db)]
        Classify -->|Precedence Metadata| SQLite
        SyncMgr -->|Deleted / Moved| Purge[Purge Document & Chunks]
        Purge --> SQLite
    end

    subgraph QueryEngine [Dual-Process Judgment-Weighted Pipeline]
        TUI[Terminal UI] -->|Query| QueryEmbed[Query Embedder]
        QueryEmbed -->|Vector| Search[Cached Matrix BLAS Cosine: Top-50]
        Search -->|Top-50| PrePrune[Deterministic Neighbor Collapse + Soft Cap]
        PrePrune -->|~25-30 Passages| Sys1Gate[Stage 1: System-1 Relevance Gate - Batched]
        Sys1Gate -->|Relevant Passages| Balance[Cross-Doc Balancing + Binary Precedence]
        Balance -->|8-10 Tagged Passages| Sys1Conflict[Stage 2: System-1 Conflict Detection & Dedup]
        Sys1Conflict -->|Curated Passages + Conflict Map| SynthRouter{Engine Mode?}

        SynthRouter -->|Local Mode| LocalLLM[Stage 3: Local Ollama Synthesis]
        SynthRouter -->|Cloud Mode| Sanitizer[Local Presidio PII Sanitizer]
        Sanitizer -->|Scrubbed Prompt| CloudLLM[Stage 3: Cloud Synthesis API]
        CloudLLM -->|Anonymized JSON| Sanitizer
        Sanitizer -->|De-anonymized Result| TUI
        LocalLLM -->|Grounded Perspectives + Conflicts| TUI
    end
```

### Key Components
- **`DirectoryWatcher` & `IndexSyncManager`:** Recursive `watchdog` monitoring (`jwrag/directory_watcher.py`) with configurable debouncing, `moved` event handling, and thread-safe hash tracking (`jwrag/sync_manager.py`).
- **`DocumentIngester`:** Coordinates parsing, one-time System-1 authority/recency classification, contextual chunking, embedding, and path-keyed upserts (`jwrag/main.py`).
- **Multi-Discipline Parsers:** `TextMarkdownParser` and `PdfParser` (`jwrag/parsers.py`) extract structural headings (`Part`, `Chapter`, `Article`, `Section`, `§`), printed paragraph numbers, native `/PageLabels`, index-calibrated page offsets, header/footer heuristics, and Roman-numeral front-matter offsets.
- **`TextChunker`:** Groups consecutive short paragraphs within the same structural boundary up to 1,024 characters with overlap (`create_chunks_from_segments`), preventing isolated-paragraph fragmentation while preserving paragraph ranges (`¶ 1-3`).
- **`SQLiteVectorStore`:** Single-file SQLite database (`jwrag/vector_store.py`) configured with `PRAGMA foreign_keys = ON`, WAL mode, `busy_timeout`, idempotent schema migrations, and a thread-safe cached normalized float32 matrix for sub-millisecond BLAS cosine search.
- **`JudgmentRetriever`:** Deterministic, zero-hyperparameter pruning (`collapse_neighbor_chunks`) and cross-document balancing with binary precedence ordering (`balance_and_tag_precedence`) (`jwrag/retriever.py`).
- **`ITriageEngine` (`OllamaTriageEngine` / `CloudTriageEngine`):** Fast System-1 triage engine (`jwrag/triage.py`) performing ingestion-time classification, batched Stage-1 relevance gating (eliminating language-dependent cosine thresholds), and single-call Stage-2 conflict detection & semantic deduplication.
- **`DataSanitizer`:** Microsoft Presidio PII scrubber (`jwrag/sanitizer.py`) with shared-namespace `anonymize_many()` to prevent placeholder collisions across context, queries, and conflict descriptions.
- **`ISynthesisEngine` (`BaseSynthesisEngine`, `OllamaSynthesisEngine`, `CloudSynthesisEngine`):** Unified Stage-3 synthesis (`jwrag/synthesis_base.py`, `jwrag/clients.py`, `jwrag/cloud_client.py`) with multi-stage JSON recovery, retry prompt escalation, and filename citation grounding.
- **`TUIRenderer`:** Renders queries, detected conflicts/tensions, synthesized options, and diacritic references (`jwrag/cli.py`).

---

## Prerequisites
- **Python 3.12 or 3.13** (`>=3.12,<3.14`, required for prebuilt `spacy` wheels)
- **`uv`** package manager installed (`pip install uv` or `brew install uv`)
- **Ollama** daemon running locally (for default air-gapped mode) with:
  - Embedding model: `qwen3-embedding:4b`
  - System-1 triage model: `strands-decider:2b-mlx-bf16`
  - System-2 synthesis model: `gemma4:26b-mlx`
- A local `./documents` folder containing searchable `.pdf`, `.md`, or `.txt` files.

---

## Installation & Setup
1. **Clone the repository and install dependencies with `uv`:**
   ```bash
   uv sync
   ```
2. **Pull required local models in Ollama:**
   ```bash
   ollama pull qwen3-embedding:4b
   ollama pull strands-decider:2b-mlx-bf16
   ollama pull gemma4:26b-mlx
   ```
   *(Tip: On Apple Silicon with sufficient unified memory, set `OLLAMA_MAX_LOADED_MODELS=3` so Ollama keeps the embedding, System-1 triage, and System-2 synthesis models resident simultaneously without model swapping.)*
3. **Run JWRAG:**
   ```bash
   uv run jwrag
   # or
   uv run python -m jwrag.main
   ```
   *(The `./documents` directory is created automatically on first run. Drop `.txt`, `.md`, or searchable `.pdf` files inside—including in subdirectories—to index them automatically.)*

---

## Detailed Manual

### 1. Directory Synchronization & Ingestion Classification
- **Startup Sweep:** Migrates any legacy relative paths in SQLite, purges records for files removed while offline, and indexes new or modified files recursively under `./documents`.
- **Live Sync:** Debounced filesystem watching detects creations, edits, moves/renames, and deletions without restarting. Document primary keys are derived deterministically from canonical resolved file paths, preventing collisions between duplicate-content files and orphaned chunks on updates/deletes.
- **One-Time Precedence Classification:** Each new/updated document is classified once at ingestion time by the System-1 triage model inspecting its filename and front matter into:
  - `is_authoritative` (`bool`): formal/binding source (statutes, regulations, official policies, clinical guidelines, approved RFCs/standards) vs. drafts, memos, or notes.
  - `publication_year` (`int | None`) and `is_recent` (`bool`, within `JWRAG_RECENCY_YEARS`, default `3`).

### 2. Dual-Process Judgment-Weighted Pipeline
Instead of relying on a hardcoded, language-sensitive cosine cutoff (`min_similarity`) and a single top-5 dump, every query runs through a structured 3-stage funnel:

1. **Top-50 Vector Recall (`<1 ms` warm):** Vectorized BLAS cosine similarity over cached normalized float32 matrices retrieves high-recall candidates.
2. **Deterministic Pre-Pruning (`<0.1 ms`):** Collapses adjacent neighbor chunks (`abs(chunk_index_diff) <= 1` in the same document) and caps each document at 6 chunks before invoking any LLM.
3. **Stage 1 — Batched System-1 Relevance Gate:** Sends compact previews in batches of ~10 to `JWRAG_TRIAGE_MODEL` (`strands-decider:2b-mlx-bf16`) to classify passages as `high`, `medium`, or `drop` (keeping up to 15 relevant passages).
4. **Cross-Doc Balancing & Binary Precedence (`<0.1 ms`):** Balances surviving passages across distinct documents (round-robin up to 2/doc, max 10 total, with automatic backfill on single-document corpora) and orders/tags them using the strict 4-tier binary precedence rule:
   - **Tier 3:** `Authority+Recency` *(overrules all)*
   - **Tier 2:** `Authority` *(overrules recency alone)*
   - **Tier 1:** `Recency` *(overrules older/undated informal sources)*
   - **Tier 0:** `Standard` *(baseline)*
5. **Stage 2 — Single-Call System-1 Conflict Detection:** Inspects the 8–10 balanced, precedence-tagged passages to surface genuine contradictions/exceptions (`ConflictPair`), drop redundant cross-document duplicates, and flag whether genuine conflict exists.
6. **Stage 3 — System-2 Judgment Synthesis:** Synthesizes contrasting options grounded in the curated passages, explicit conflict map, and binary precedence tags—avoiding artificial disagreement when sources agree. Includes multi-stage JSON recovery (direct parse → fence strip → regex → escalated retry → hard fallback) and grounds returned citations against retrieved filenames.

### 3. Interactive Querying (TUI)
At the `> ` prompt, type any question and press `Enter`. Output is organized into clear sections:
- **`--- Query ---`**: Your submitted question.
- **`--- Conflicts & Tensions ---`** *(shown when genuine tensions are detected)*: Explicit chunk-level tensions identified during Stage-2 triage.
- **`--- Options ---`**: Structured analytical perspectives with titles, reasoning, and actionable conclusions.
- **`--- References ---`**: Grounded citations formatted with standard typographic diacritics (e.g., `- clinical_policy.pdf (Ch. 2, § 1.3, p. 14, ¶ 3)`).

Type `exit` or `quit` (or press `Ctrl+C`) to stop the watcher and close clients cleanly.

### 4. Data Privacy & Execution Modes
- **Local Mode (`JWRAG_ENGINE=local`, default):** 100% air-gapped. Embeddings, SQLite storage, System-1 triage, and System-2 synthesis run strictly against `http://localhost:11434`. Verified by socket-blocking air-gap integration tests.
- **Cloud Mode (`JWRAG_ENGINE=cloud`):** Routes embeddings, System-1 triage, and System-2 synthesis through an OpenAI-compatible API while scrubbing PII locally with Microsoft Presidio (`DataSanitizer.anonymize_many`) using a single shared placeholder namespace across context, queries, and conflict descriptions—preventing placeholder collisions and restoring original entities locally after inference.

### 5. Configuration & Customization
Configure JWRAG via a `.env` file in the project root:

**Local Ollama (Default & Air-Gapped):**
```env
JWRAG_ENGINE=local
JWRAG_EMBEDDING_MODEL=qwen3-embedding:4b
JWRAG_TRIAGE_MODEL=strands-decider:2b-mlx-bf16
JWRAG_SYNTHESIS_MODEL=gemma4:26b-mlx
JWRAG_RECENCY_YEARS=3
JWRAG_BASE_URL=http://localhost:11434
```

**Cloud Mode (with Local PII Sanitization):**
```env
JWRAG_ENGINE=cloud
JWRAG_CLOUD_API_KEY=sk-your-api-key
JWRAG_EMBEDDING_MODEL=text-embedding-3-small
JWRAG_TRIAGE_MODEL=gemini-decision-2       # or jev-1.16 / gemini-decision-1 (System-1 decision models)
JWRAG_SYNTHESIS_MODEL=gpt-6.2-sol          # or gpt-5.4
JWRAG_RECENCY_YEARS=3
JWRAG_BASE_URL=https://api.openai.com/v1   # or an OpenAI-compatible router/gateway for multi-provider models
```
*(Note: Dedicated System-1 decision models such as `gemini-decision-2` / `gemini-decision-1` and TypeSafe AI's `jev-1.16` require an OpenAI-compatible gateway/router or provider-specific adapter; when targeting `https://api.openai.com/v1` directly without a router, use a fast OpenAI tier such as `gpt-6-luna` or `gpt-5.4-mini`.)*

---

## Testing & Verification
Run the full unit, integration, and air-gap test suite:
```bash
uv run pytest -v
```

---

## Troubleshooting
| Issue | Cause | Resolution |
|-------|-------|------------|
| `Ollama connection refused` / health check warning | Ollama daemon is not running | Start Ollama and verify `http://localhost:11434/api/tags` responds. |
| Slow queries between Stage 1/2 and Stage 3 | Ollama evicting and reloading models in VRAM | Set `OLLAMA_MAX_LOADED_MODELS=3` or pick a smaller quantized `JWRAG_TRIAGE_MODEL` / `JWRAG_SYNTHESIS_MODEL`. |
| `uv sync` fails building `spacy` | Running Python 3.14+ | Use Python 3.12 or 3.13 (`uv python install 3.13 && uv sync --python 3.13`). |
| Warning about embedding dimension mismatch | Switched embedding models against an existing DB | Delete `jwrag_index.db` and restart JWRAG to re-index cleanly with the new embedding model. |
| `Parsing Failure` option returned | Synthesis model returned non-JSON output after retries | Check logs for raw model output and confirm your `JWRAG_SYNTHESIS_MODEL` supports structured JSON. |

---

## License
This project is licensed under the GNU General Public License v3.0 (GPLv3). See the [LICENSE](LICENSE) file for details.
