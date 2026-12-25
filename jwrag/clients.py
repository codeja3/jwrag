from typing import List, Optional
import httpx
import numpy as np
from loguru import logger

from jwrag.models import Chunk, SynthesisOption, SynthesisResult, TriageReport
from jwrag.synthesis_base import BaseSynthesisEngine


class OllamaSynthesisEngine(BaseSynthesisEngine):
    """Handles embedding generation and LLM-based synthesis via local Ollama server."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        embedding_model: str = "qwen3-embedding:4b",
        synthesis_model: str = "gemma4:26b-mlx",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embedding_model = embedding_model
        self.synthesis_model = synthesis_model
        self.client = httpx.Client(timeout=120.0)

    def check_health(self) -> bool:
        """Verifies connectivity to the local Ollama daemon via /api/tags."""
        try:
            response = self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Ollama health check failed at {self.base_url}: {e}")
            return False

    def close(self) -> None:
        """Closes the underlying HTTP client."""
        self.client.close()

    def generate_embedding(self, text: str) -> np.ndarray:
        """Generates an embedding vector for the given text using Ollama's API."""
        try:
            response = self.client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embedding_model, "prompt": text},
            )
            response.raise_for_status()
            data = response.json()
            return np.array(data["embedding"], dtype=np.float32)
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama embedding request failed with status {e.response.status_code}: {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Failed to generate embedding for text: {e}")
            raise

    def synthesize(
        self,
        query: str,
        chunks: List[Chunk],
        triage_report: Optional[TriageReport] = None,
    ) -> SynthesisResult:
        """Constructs prompt, requests LLM synthesis from Ollama, and parses the multi-perspective result."""
        context_text = self.format_context(chunks)
        triage_section = self.format_triage_section(triage_report)
        max_retries = 2

        for attempt in range(max_retries + 1):
            prompt = self.build_prompt(
                query,
                context_text,
                strict_json_retry=(attempt > 0),
                triage_section=triage_section,
            )
            try:
                response = self.client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": self.synthesis_model, "prompt": prompt, "stream": False},
                )
                response.raise_for_status()
                raw_response = response.json().get("response", "")

                parsed_data = self._parse_json(raw_response)
                if parsed_data and "options" in parsed_data:
                    return self._build_synthesis_result(
                        query,
                        parsed_data,
                        chunks=chunks,
                        triage_report=triage_report,
                    )

                logger.warning(f"Attempt {attempt + 1}: Failed to extract valid JSON options. Retrying...")

            except httpx.HTTPStatusError as e:
                logger.error(f"Ollama synthesis request failed with status {e.response.status_code}: {e.response.text}")
                raise
            except Exception as e:
                logger.error(f"Synthesis attempt {attempt + 1} failed: {e}")

        logger.error("Exhausted all retries for LLM synthesis. Returning hard fallback.")
        return SynthesisResult(
            query=query,
            options=[
                SynthesisOption(
                    title="Parsing Failure",
                    reasoning="The model failed to generate valid structured output. Please try again or check logs.",
                    conclusions=[],
                )
            ],
            references=[],
        )
