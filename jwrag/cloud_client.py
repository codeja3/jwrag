from typing import Dict, List, Optional, Tuple
import numpy as np
from loguru import logger
from openai import OpenAI

from jwrag.models import Chunk, SynthesisOption, SynthesisResult, TriageReport
from jwrag.sanitizer import DataSanitizer
from jwrag.synthesis_base import BaseSynthesisEngine


class CloudSynthesisEngine(BaseSynthesisEngine):
    """Handles embedding generation and LLM-based synthesis via Cloud API with local PII sanitization."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        embedding_model: str = "text-embedding-3-small",
        synthesis_model: str = "gpt-6.2-sol",
    ) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.embedding_model = embedding_model
        self.synthesis_model = synthesis_model
        self.sanitizer = DataSanitizer()

    def _anonymize_inputs(
        self,
        context_text: str,
        query: str,
        triage_section: str = "",
    ) -> Tuple[str, str, str, Dict[str, str]]:
        """Anonymizes context, query, and triage conflicts together without placeholder collisions."""
        # Respect instance-level monkeypatches on `anonymize` (e.g., in unit tests)
        if "anonymize" in self.sanitizer.__dict__:
            anon_context, ctx_map = self.sanitizer.anonymize(context_text)
            anon_query, query_map = self.sanitizer.anonymize(query)
            anon_triage, triage_map = self.sanitizer.anonymize(triage_section) if triage_section else ("", {})
            return anon_context, anon_query, anon_triage, {**ctx_map, **query_map, **triage_map}

        anon_list, mapping = self.sanitizer.anonymize_many([context_text, query, triage_section])
        return anon_list[0], anon_list[1], anon_list[2], mapping

    def generate_embedding(self, text: str) -> np.ndarray:
        """Sanitizes text and generates an embedding vector using the Cloud API."""
        anon_text, _ = self.sanitizer.anonymize(text)

        try:
            response = self.client.embeddings.create(
                input=anon_text,
                model=self.embedding_model,
            )
            return np.array(response.data[0].embedding, dtype=np.float32)
        except Exception as e:
            logger.error(f"Cloud embedding request failed: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """Sanitizes and embeds a batch of texts in a single Cloud API request."""
        if not texts:
            return []
        if "anonymize" in self.sanitizer.__dict__:
            anon_texts = [self.sanitizer.anonymize(t)[0] for t in texts]
        else:
            anon_texts, _ = self.sanitizer.anonymize_many(texts)

        try:
            response = self.client.embeddings.create(
                input=anon_texts,
                model=self.embedding_model,
            )
            return [np.array(item.embedding, dtype=np.float32) for item in response.data]
        except Exception as e:
            logger.error(f"Cloud batch embedding request failed: {e}")
            raise

    def synthesize(
        self,
        query: str,
        chunks: List[Chunk],
        triage_report: Optional[TriageReport] = None,
    ) -> SynthesisResult:
        """Constructs citation-prefixed prompt, sanitizes PII, synthesizes, and de-anonymizes."""
        context_text = self.format_context(chunks)
        triage_section = self.format_triage_section(triage_report)
        anon_context, anon_query, anon_triage, mapping = self._anonymize_inputs(
            context_text, query, triage_section
        )
        max_retries = 2

        for attempt in range(max_retries + 1):
            prompt = self.build_prompt(
                anon_query,
                anon_context,
                strict_json_retry=(attempt > 0),
                triage_section=anon_triage,
            )
            try:
                response = self.client.chat.completions.create(
                    model=self.synthesis_model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"} if "gpt" in self.synthesis_model else None,
                )

                raw_response = response.choices[0].message.content or ""
                parsed_data = self._parse_json(raw_response)
                if parsed_data and "options" in parsed_data:
                    return self._build_synthesis_result(
                        query,
                        parsed_data,
                        chunks=chunks,
                        transform=lambda s: self.sanitizer.deanonymize(s, mapping),
                        triage_report=triage_report,
                    )

                logger.warning(f"Attempt {attempt + 1}: Failed to extract valid JSON options. Retrying...")

            except Exception as e:
                logger.error(f"Cloud synthesis attempt {attempt + 1} failed: {e}")

        logger.error("Exhausted all retries for LLM synthesis. Returning hard fallback.")
        return SynthesisResult(
            query=query,
            options=[
                SynthesisOption(
                    title="Parsing Failure",
                    reasoning="The model failed to generate valid structured output.",
                    conclusions=[],
                )
            ],
            references=[],
            conflicts=list(triage_report.conflicts) if triage_report is not None else [],
            has_genuine_conflict=triage_report.has_genuine_conflict if triage_report is not None else None,
        )
