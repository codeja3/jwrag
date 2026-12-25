# JWRAG Project TODO List

Active task tracker for JWRAG. Strict TDD (RED → GREEN → Refactor) and granular commits apply to every task. See `AGENTS.md` and `SPEC.md` for architecture details.

## Completed Milestones
- [x] **Phases 1–7**: Core scaffold (`uv`), frozen DTOs, SQLite + NumPy vector store, text/markdown/PDF parsers, hierarchical chunker, Ollama embedding & synthesis engine with JSON recovery, `watchdog` sync pipeline, TUI, and end-to-end wiring.
- [x] **Phase 8**: Cloud mode (`CloudSynthesisEngine`) with local Microsoft Presidio PII scrubbing (`DataSanitizer`) and `.env` configuration.
- [x] **Phases 9–14**: Dynamic `markers` citation abstraction, native `/PageLabels` detection, header/footer heuristics, subject-index page calibration, Roman-numeral front-matter offsets, structural heading/paragraph extraction, and typographic diacritic rendering (`Part`, `Ch.`, `Art.`, `§`, `p.`, `¶`).
- [x] **Phase 15**: Multi-discipline generalization (scrubbed corpus-specific references from code and history), SQLite FK cascade/WAL/path-keyed `doc_id` fixes, cached vectorized BLAS cosine search, contextual segment chunking, shared `BaseSynthesisEngine` with cloud citation parity & collision-free `anonymize_many`, `IDirectoryWatcher` compliance, `DocumentIngester` extraction, and air-gap integration tests.
- [x] **Phase 16**: Dual-process Judgment-Weighted Retrieval & Synthesis:
  - [x] **Task 16.1**: Updated `SPEC.md` and `TODO.md` with the 3-stage System-1 → System-2 funnel.
  - [x] **Task 16.2**: Binary precedence DTOs (`Authority+Recency > Authority > Recency > Standard`), `ITriageEngine`, `JWRAG_TRIAGE_MODEL` / `JWRAG_RECENCY_YEARS` config, and SQLite metadata migration.
  - [x] **Task 16.3**: Deterministic `JudgmentRetriever` (`collapse_neighbor_chunks`, `balance_and_tag_precedence`).
  - [x] **Task 16.4**: `OllamaTriageEngine` (`strands-decider:2b-mlx-bf16`) and PII-sanitized `CloudTriageEngine`.
  - [x] **Task 16.5**: Conflict- and precedence-aware System-2 synthesis and `--- Conflicts & Tensions ---` TUI rendering.
  - [x] **Task 16.6**: Full 3-stage pipeline integration in `main.py` and end-to-end verification.
- [x] **Repo Ergonomics & Contract Sync**: Added `AGENTS.md` and `.env.example`, removed stale `Modelfile`, reconciled `PRD.md`, `SPEC.md`, `INSTRUCTIONS.md`, `MEMORY.md` (with ADR log), `TODO.md`, and `README.md`.

## Backlog (Next)
- [ ] Optional user overrides manifest (e.g., `sources.yaml` or folder conventions) to manually pin document authority/recency tiers.
- [ ] Golden query evaluation suite measuring retrieval recall, conflict detection precision, and citation accuracy across sample multi-discipline fixtures.
