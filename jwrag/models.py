import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


_PRECEDENCE_LABELS: Dict[int, str] = {
    3: "Authority+Recency",
    2: "Authority",
    1: "Recency",
    0: "Standard",
}


@dataclasses.dataclass(frozen=True)
class DocumentMetadata:
    """Immutable metadata representing a document in the index."""
    id: str
    filepath: Path
    filename: str
    file_hash: str
    last_modified: float
    is_authoritative: bool = False
    publication_year: Optional[int] = None
    is_recent: bool = False

    @property
    def precedence_tier(self) -> int:
        """Binary precedence tier: Authority+Recency (3) > Authority (2) > Recency (1) > Standard (0)."""
        return (2 if self.is_authoritative else 0) + (1 if self.is_recent else 0)

    @property
    def precedence_label(self) -> str:
        """Human-readable label for the binary precedence tier."""
        return _PRECEDENCE_LABELS[self.precedence_tier]


@dataclasses.dataclass(frozen=True)
class Chunk:
    """Immutable chunk of text with its associated embedding and metadata."""
    id: str
    document_id: str
    chunk_index: int
    text_content: str
    embedding: np.ndarray
    metadata: Dict[str, Any]


@dataclasses.dataclass(frozen=True)
class ConflictPair:
    """Immutable record of a semantic conflict or tension between two retrieved chunks."""
    chunk_a_id: str
    chunk_b_id: str
    tension: str


@dataclasses.dataclass(frozen=True)
class TriageReport:
    """Immutable output of Stage-2 System-1 conflict detection and semantic deduplication."""
    selected_chunks: List[Chunk]
    conflicts: List[ConflictPair] = dataclasses.field(default_factory=list)
    has_genuine_conflict: bool = False
    dropped_duplicate_ids: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class SynthesisOption:
    """Immutable representation of a single judgment perspective."""
    title: str
    reasoning: str
    conclusions: List[str]


@dataclasses.dataclass(frozen=True)
class Reference:
    """Immutable citation mapping to a document location."""
    filename: str
    markers: Dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class SynthesisResult:
    """Immutable result containing query, options, references, and optional conflict metadata."""
    query: str
    options: List[SynthesisOption]
    references: List[Reference]
    conflicts: List[ConflictPair] = dataclasses.field(default_factory=list)
    has_genuine_conflict: Optional[bool] = None
