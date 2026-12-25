"""JWRAG: Judgment-Weighted Retrieval-Augmented Generation."""

from jwrag.config import Config, load_config
from jwrag.main import DocumentIngester, JWRAGApp
from jwrag.models import (
    Chunk,
    ConflictPair,
    DocumentMetadata,
    Reference,
    SynthesisOption,
    SynthesisResult,
    TriageReport,
)

__all__ = [
    "Chunk",
    "Config",
    "ConflictPair",
    "DocumentIngester",
    "DocumentMetadata",
    "JWRAGApp",
    "Reference",
    "SynthesisOption",
    "SynthesisResult",
    "TriageReport",
    "load_config",
]
