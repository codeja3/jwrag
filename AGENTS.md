# AGENTS.md — JWRAG Developer & Agent Guide

JWRAG (Judgment-Weighted Retrieval-Augmented Generation) is a multi-discipline, local-first decision-support RAG system built with Python 3.12–3.13, `uv`, SQLite + NumPy, and dual-process LLM inference (fast System-1 triage → heavy System-2 synthesis).

## Quick Commands

```bash
# Run full test suite (all tests must pass before committing)
uv run pytest -q
# Offline / sandboxed environment (skip lockfile resolution)
uv run --no-sync pytest -q

# Launch interactive CLI
uv run jwrag
```

## Module Map (`jwrag/`)

| Module | Single Responsibility |
|---|---|
| `models.py` | Frozen DTOs: `DocumentMetadata` (with binary `precedence_tier`/`precedence_label`), `Chunk`, `ConflictPair`, `TriageReport`, `SynthesisOption`, `Reference`, `SynthesisResult`. |
| `interfaces.py` | Abstract base classes: `IVectorStore`, `IDirectoryWatcher`, `IDocumentParser`, `ITriageEngine`, `ISynthesisEngine`. |
| `config.py` | Loads `.env` into `Config` (`local` vs `cloud`, embedding/triage/synthesis models, `recency_years`). |
| `parsers.py` | Multi-discipline `.txt`, `.md`, and searchable `.pdf` parsing (headings, printed paragraphs, `/PageLabels`, index/front-matter page calibration). |
| `chunker.py` | Hierarchical text chunking + `create_chunks_from_segments()` contextual paragraph grouping with overlap. |
| `vector_store.py` | SQLite WAL + FK-cascade storage, idempotent migrations, cached normalized float32 matrix BLAS cosine search. |
| `retriever.py` | Deterministic zero-`λ` `JudgmentRetriever`: `collapse_neighbor_chunks()` and `balance_and_tag_precedence()`. |
| `triage.py` | System-1 `ITriageEngine` (`OllamaTriageEngine`, `CloudTriageEngine`): ingestion classification, batched Stage-1 relevance gate, Stage-2 conflict detection & semantic dedup. |
| `synthesis_base.py` | Shared Stage-3 prompt builder, multi-stage JSON recovery, retry escalation, and reference filename grounding. |
| `clients.py` | Local Ollama `OllamaSynthesisEngine` + `/api/tags` health check. |
| `cloud_client.py` | OpenAI-compatible `CloudSynthesisEngine` behind local Presidio PII scrubbing. |
| `sanitizer.py` | `DataSanitizer` with shared-namespace `anonymize_many()` preventing placeholder collisions across inputs. |
| `sync_manager.py` | Thread-safe MD5 hash tracking (`IndexSyncManager`) for filesystem change detection. |
| `directory_watcher.py` | Recursive, debounced `watchdog` wrapper implementing `IDirectoryWatcher` (handles create/modify/move/delete). |
| `cli.py` | `TUIRenderer` formatting query, conflicts, options, and typographic diacritic citations (`Part`, `Ch.`, `Art.`, `§`, `p.`, `¶`). |
| `main.py` | `DocumentIngester`, `JWRAGApp` (3-stage query pipeline), and `run()` CLI entrypoint. |

## Non-Negotiable Invariants

1. **SQLite Integrity:** Every connection must keep `PRAGMA foreign_keys = ON`, `journal_mode = WAL`, and `busy_timeout`. Never use content hashes as document primary keys—document IDs are canonical SHA-256 hashes of the resolved filepath (`compute_document_id`).
2. **Privacy & Cloud Parity:** Local mode (`JWRAG_ENGINE=local`) must never initiate non-localhost network connections (verified by `tests/test_integration_and_airgap.py`). Cloud mode (`JWRAG_ENGINE=cloud`) must scrub PII via `DataSanitizer.anonymize_many()` across context, queries, and conflict summaries before any API call, and maintain full citation parity with local mode.
3. **Binary Precedence Hierarchy:** `Authority+Recency (3) > Authority (2) > Recency (1) > Standard (0)`. Documents are classified once at ingestion time; do not add floating-point weight hyperparameters without updating `SPEC.md`.
4. **Python Version:** Constrained to `>=3.12,<3.14` in `pyproject.toml` for prebuilt `spacy` wheels.
5. **Sensitive Data Hygiene:** Never commit files under `documents/`, `.env`, or `jwrag_index.db`. Keep parsers and tests strictly discipline-agnostic.

## Workflow & Docs

- **Contract first:** `SPEC.md` is the architectural source of truth; `TODO.md` tracks active tasks; `MEMORY.md` holds concise project state.
- **Strict TDD:** Write failing tests first (RED), implement minimum clean code (GREEN), refactor, then make a granular commit (`feat(phase-N): ...` / `fix(...): ...`).
- **Environment template:** See `.env.example` for all supported environment variables.
