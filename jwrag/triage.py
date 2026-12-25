import abc
from typing import Dict, List, Optional, Set, Tuple

import httpx
from loguru import logger
from openai import OpenAI

from jwrag.interfaces import ITriageEngine
from jwrag.models import Chunk, ConflictPair, TriageReport
from jwrag.sanitizer import DataSanitizer
from jwrag.synthesis_base import BaseSynthesisEngine


class BaseTriageEngine(ITriageEngine):
    """Shared System-1 triage logic for ingestion classification, relevance gating, and conflict detection."""

    @abc.abstractmethod
    def _complete(self, prompt: str) -> str:
        """Executes a fast, low-temperature completion against the System-1 model."""
        pass

    def _prepare_texts(self, texts: List[str]) -> Tuple[List[str], Dict[str, str]]:
        """Hook allowing subclasses (e.g., Cloud) to sanitize texts before sending."""
        return texts, {}

    def _restore_text(self, text: str, mapping: Dict[str, str]) -> str:
        """Hook allowing subclasses to de-anonymize returned strings."""
        return text

    def classify_document(
        self,
        filename: str,
        front_matter: str,
        current_year: int,
        recency_years: int = 3,
    ) -> Tuple[bool, Optional[int], bool]:
        """Classifies authority and publication recency once at document ingestion time."""
        snippet = front_matter[:2000]
        prepared, _ = self._prepare_texts([filename, snippet])
        prompt = f"""Classify the document below for a multi-discipline decision-support index.

Return ONLY valid JSON:
{{"is_authoritative": true/false, "publication_year": 2025 or null}}

Rules:
- "is_authoritative" is true ONLY for formal, primary, or binding sources (statutes, regulations, official policies, clinical guidelines, approved RFCs/standards, peer-reviewed standards). False for drafts, informal memos, notes, commentary, or personal opinions.
- "publication_year" is the 4-digit publication or revision year if stated in the filename or front matter, else null.

FILENAME: {prepared[0]}
FRONT MATTER:
{prepared[1]}
"""
        try:
            raw = self._complete(prompt)
            parsed = BaseSynthesisEngine._parse_json(raw)
            if not parsed:
                logger.warning(f"Document classification parse failed for '{filename}'; using defaults.")
                return False, None, False

            is_authoritative = bool(parsed.get("is_authoritative", False))
            raw_year = parsed.get("publication_year")
            pub_year: Optional[int] = None
            if isinstance(raw_year, int) and not isinstance(raw_year, bool):
                if 1800 <= raw_year <= current_year + 2:
                    pub_year = raw_year
            elif isinstance(raw_year, str) and raw_year.isdigit():
                y = int(raw_year)
                if 1800 <= y <= current_year + 2:
                    pub_year = y

            is_recent = pub_year is not None and (current_year - pub_year) <= recency_years
            return is_authoritative, pub_year, is_recent
        except Exception as e:
            logger.warning(f"Document classification failed for '{filename}': {e}")
            return False, None, False

    def filter_relevant_chunks(
        self,
        query: str,
        chunks: List[Chunk],
        batch_size: int = 10,
        max_keep: int = 15,
    ) -> List[Chunk]:
        """Batched Stage-1 System-1 relevance gate eliminating language-dependent similarity cutoffs."""
        if not chunks or max_keep <= 0:
            return []

        high_chunks: List[Chunk] = []
        medium_chunks: List[Chunk] = []
        seen_ids: Set[str] = set()

        for start in range(0, len(chunks), max(1, batch_size)):
            batch = chunks[start : start + max(1, batch_size)]
            chunk_by_id = {c.id: c for c in batch}

            raw_texts = [query] + [c.text_content[:400] for c in batch]
            prepared, _ = self._prepare_texts(raw_texts)
            prep_query = prepared[0]
            prep_snippets = prepared[1:]

            items_block = "\n\n".join(
                f"[ID: {c.id} | Document: {c.metadata.get('filename', 'Unknown')} | Markers: {c.metadata.get('markers', {})}]\n{snippet}"
                for c, snippet in zip(batch, prep_snippets)
            )

            # Place USER QUERY first to maximize KV prefix cache reuse across batches
            prompt = f"""USER QUERY:
{prep_query}

TASK:
Grade each candidate passage's relevance to the USER QUERY for decision support.
Return ONLY valid JSON classifying every candidate ID into one of three lists:
{{"high": ["id1"], "medium": ["id2"], "drop": ["id3"]}}

- "high": directly answers, regulates, or provides primary evidence for the query.
- "medium": provides helpful context, exception, or secondary perspective.
- "drop": irrelevant, off-topic, or boilerplate noise.

CANDIDATES:
{items_block}
"""
            try:
                raw = self._complete(prompt)
                parsed = BaseSynthesisEngine._parse_json(raw)
                if not parsed or not any(k in parsed for k in ("high", "medium", "drop")):
                    logger.warning("Stage-1 relevance gate failed to parse JSON; keeping batch as fallback.")
                    for c in batch:
                        if c.id not in seen_ids:
                            medium_chunks.append(c)
                            seen_ids.add(c.id)
                    continue

                for cid in parsed.get("high", []):
                    cid_str = str(cid)
                    if cid_str in chunk_by_id and cid_str not in seen_ids:
                        high_chunks.append(chunk_by_id[cid_str])
                        seen_ids.add(cid_str)

                for cid in parsed.get("medium", []):
                    cid_str = str(cid)
                    if cid_str in chunk_by_id and cid_str not in seen_ids:
                        medium_chunks.append(chunk_by_id[cid_str])
                        seen_ids.add(cid_str)
            except Exception as e:
                logger.warning(f"Stage-1 relevance gate batch failed ({e}); keeping batch as fallback.")
                for c in batch:
                    if c.id not in seen_ids:
                        medium_chunks.append(c)
                        seen_ids.add(c.id)

        ranked = high_chunks + medium_chunks
        return ranked[:max_keep]

    def detect_conflicts(self, query: str, chunks: List[Chunk]) -> TriageReport:
        """Single-call Stage-2 conflict detection and semantic deduplication over balanced passages."""
        if not chunks:
            return TriageReport(selected_chunks=[], conflicts=[], has_genuine_conflict=False)

        chunk_by_id = {c.id: c for c in chunks}
        raw_texts = [query] + [c.text_content for c in chunks]
        prepared, mapping = self._prepare_texts(raw_texts)
        prep_query = prepared[0]
        prep_bodies = prepared[1:]

        passages_block = "\n\n---\n\n".join(
            (
                f"[ID: {c.id} | Document: {c.metadata.get('filename', 'Unknown')} | "
                f"Precedence: {c.metadata.get('precedence_label', 'Standard')} | "
                f"Markers: {c.metadata.get('markers', {})}]\n{body}"
            )
            for c, body in zip(chunks, prep_bodies)
        )

        prompt = f"""USER QUERY:
{prep_query}

TASK:
Analyze the passages below to detect genuine conflicts/tensions and redundant semantic duplicates.
Return ONLY valid JSON:
{{
  "has_genuine_conflict": true/false,
  "conflicts": [
    {{"chunk_a_id": "id1", "chunk_b_id": "id2", "tension": "Brief factual explanation of contradiction, exception, or trade-off"}}
  ],
  "duplicate_ids": ["id3"]
}}

Rules:
- Only report genuine contradictions, exceptions, or opposing recommendations in "conflicts". If sources agree, set "has_genuine_conflict": false and "conflicts": [].
- Use ONLY exact chunk IDs shown in [ID: ...].
- List redundant passages that merely repeat another higher-precedence passage in "duplicate_ids". Never mark all passages as duplicates.

PASSAGES:
{passages_block}
"""
        try:
            raw = self._complete(prompt)
            parsed = BaseSynthesisEngine._parse_json(raw)
            if not parsed:
                logger.warning("Stage-2 conflict detection parse failed; passing chunks through unchanged.")
                return TriageReport(selected_chunks=list(chunks), conflicts=[], has_genuine_conflict=False)

            valid_ids = set(chunk_by_id.keys())
            raw_dups = [str(d) for d in parsed.get("duplicate_ids", []) if str(d) in valid_ids]
            # Never drop every passage
            dup_set: Set[str] = set()
            for dup_id in raw_dups:
                if len(valid_ids) - len(dup_set) > 1:
                    dup_set.add(dup_id)

            kept_chunks = [c for c in chunks if c.id not in dup_set]
            kept_ids = {c.id for c in kept_chunks}

            conflicts: List[ConflictPair] = []
            for item in parsed.get("conflicts", []):
                if not isinstance(item, dict):
                    continue
                cid_a = str(item.get("chunk_a_id", ""))
                cid_b = str(item.get("chunk_b_id", ""))
                tension = self._restore_text(str(item.get("tension", "")), mapping).strip()
                if cid_a in kept_ids and cid_b in kept_ids and cid_a != cid_b and tension:
                    conflicts.append(ConflictPair(chunk_a_id=cid_a, chunk_b_id=cid_b, tension=tension))

            has_conflict = bool(parsed.get("has_genuine_conflict", False)) and bool(conflicts)
            return TriageReport(
                selected_chunks=kept_chunks,
                conflicts=conflicts,
                has_genuine_conflict=has_conflict,
                dropped_duplicate_ids=[d for d in raw_dups if d in dup_set],
            )
        except Exception as e:
            logger.warning(f"Stage-2 conflict detection failed ({e}); passing chunks through unchanged.")
            return TriageReport(selected_chunks=list(chunks), conflicts=[], has_genuine_conflict=False)


class OllamaTriageEngine(BaseTriageEngine):
    """Local System-1 triage engine powered by a fast Ollama model (default: strands-decider:2b-mlx-bf16)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        triage_model: str = "strands-decider:2b-mlx-bf16",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.triage_model = triage_model
        self.client = httpx.Client(timeout=60.0)

    def _complete(self, prompt: str) -> str:
        response = self.client.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.triage_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0},
            },
        )
        response.raise_for_status()
        return str(response.json().get("response", ""))

    def close(self) -> None:
        """Closes the underlying HTTP client."""
        self.client.close()


class CloudTriageEngine(BaseTriageEngine):
    """Cloud System-1 triage engine with local Presidio PII sanitization."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        triage_model: str = "gemini-decision-2",
        sanitizer: Optional[DataSanitizer] = None,
    ) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.triage_model = triage_model
        self.sanitizer = sanitizer if sanitizer is not None else DataSanitizer()

    def _prepare_texts(self, texts: List[str]) -> Tuple[List[str], Dict[str, str]]:
        return self.sanitizer.anonymize_many(texts)

    def _restore_text(self, text: str, mapping: Dict[str, str]) -> str:
        return self.sanitizer.deanonymize(text, mapping)

    def _complete(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.triage_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"} if "gpt" in self.triage_model else None,
        )
        return response.choices[0].message.content or ""
