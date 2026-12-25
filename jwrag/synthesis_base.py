import json
import re
from typing import Callable, List, Optional
import numpy as np
from loguru import logger

from jwrag.interfaces import ISynthesisEngine
from jwrag.models import Chunk, Reference, SynthesisOption, SynthesisResult

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_RETRY_ESCALATION = (
    "\n\nCRITICAL: Output ONLY raw JSON. Do not include markdown fences, "
    "explanations, or trailing text."
)


class BaseSynthesisEngine(ISynthesisEngine):
    """Shared prompt construction, JSON recovery, and citation grounding for synthesis engines."""

    def generate_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """Generates embeddings for multiple texts. Subclasses may override with batch APIs."""
        return [self.generate_embedding(text) for text in texts]

    @staticmethod
    def format_context(chunks: List[Chunk]) -> str:
        """Formats retrieved chunks with explicit document and location marker prefixes."""
        context_blocks = []
        for chunk in chunks:
            fname = chunk.metadata.get("filename", "Unknown")
            markers = chunk.metadata.get("markers", {})
            context_blocks.append(f"[Document: {fname}, Markers: {markers}]\n{chunk.text_content}")
        return "\n\n---\n\n".join(context_blocks)

    @staticmethod
    def build_prompt(query: str, context_text: str, strict_json_retry: bool = False) -> str:
        """Builds the multi-perspective judgment synthesis prompt."""
        prompt = f"""You are JWRAG (Judgment-Weighted RAG), a multi-perspective decision-support engine applicable across legal, medical, engineering, financial, academic, and operational domains.
Analyze the provided document context below to answer the user's query.

INSTRUCTIONS:
1. Provide at least two distinct, non-identical judgment options or perspectives (e.g., Option A: Conservative/Compliance-first, Option B: Adaptive/Efficiency-first).
2. For each option, specify:
      - A descriptive Title.
      - Detailed Reasoning based on the text.
      - Key Conclusions or actions.
3. Reference ONLY the provided context. If the context does not contain enough information, explain that.
4. Format your output strictly in JSON according to this structure:
{{
     "options": [
       {{
         "title": "Option Title",
         "reasoning": "Detailed justification...",
         "conclusions": ["Conclusion 1", "Conclusion 2"]
       }}
     ],
     "references": [
       {{
         "filename": "document_name.pdf",
         "markers": {{
           "chapter": "2",
           "section": "1.3",
           "page": "12",
           "paragraph": "3"
         }}
       }}
     ]
}}
5. Populate the `references` array using ONLY the filenames and location markers provided in the CONTEXT blocks (e.g., part, chapter, article, section, clause, page, paragraph).

---
CONTEXT:
{context_text}
---
USER QUERY:
{query}
"""
        if strict_json_retry:
            prompt += _RETRY_ESCALATION
        return prompt

    @staticmethod
    def _parse_json(raw_text: str) -> Optional[dict]:
        """Implements the multi-stage JSON parsing pipeline (direct -> fences -> regex)."""
        if not raw_text:
            return None

        # 1. Direct Parse
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # 2. Markdown Fence Stripping
        cleaned = _FENCE_RE.sub("", raw_text).strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # 3. Regex Extraction
        match = _JSON_OBJECT_RE.search(raw_text)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

        return None

    @staticmethod
    def _build_synthesis_result(
        query: str,
        parsed_data: dict,
        chunks: Optional[List[Chunk]] = None,
        transform: Optional[Callable[[str], str]] = None,
    ) -> SynthesisResult:
        """Maps parsed JSON into a SynthesisResult, optionally transforming text and grounding citations."""
        tx = transform if transform is not None else (lambda s: s)

        raw_options = parsed_data.get("options", [])
        if len(raw_options) < 2:
            logger.warning(
                f"Synthesis returned {len(raw_options)} option(s); expected at least 2 distinct perspectives."
            )

        synthesis_options: List[SynthesisOption] = []
        for opt in raw_options:
            if not isinstance(opt, dict):
                continue
            synthesis_options.append(
                SynthesisOption(
                    title=tx(str(opt.get("title", "Untitled"))),
                    reasoning=tx(str(opt.get("reasoning", ""))),
                    conclusions=[tx(str(c)) for c in opt.get("conclusions", [])],
                )
            )

        known_filenames = {
            str(c.metadata["filename"])
            for c in (chunks or [])
            if c.metadata and c.metadata.get("filename")
        }

        references: List[Reference] = []
        for ref in parsed_data.get("references", []):
            if not isinstance(ref, dict):
                continue
            fname = tx(str(ref.get("filename", "Unknown")))
            if known_filenames and fname not in known_filenames:
                logger.warning(f"Filtered ungrounded reference filename '{fname}' not present in retrieved chunks.")
                continue
            raw_markers = ref.get("markers", {})
            markers = (
                {tx(str(k)): tx(str(v)) for k, v in raw_markers.items()}
                if isinstance(raw_markers, dict)
                else {}
            )
            references.append(Reference(filename=fname, markers=markers))

        return SynthesisResult(query=query, options=synthesis_options, references=references)
