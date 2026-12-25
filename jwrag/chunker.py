from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from jwrag.models import Chunk


class TextChunker:
    """Splits text content into overlapping chunks based on hierarchical separators."""

    def __init__(self, chunk_size: int = 1024, overlap: int = 200) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _find_split_point(self, text: str, start: int, end: int) -> int:
        """Finds the best split point within [start, end] using hierarchical separators."""
        for sep in self.separators:
            pos = text.rfind(sep, start, end)
            if pos != -1:
                return pos + len(sep)
        return end

    def chunk(self, text: str) -> List[str]:
        """Splits text into chunks respecting size, overlap, and separators.
        
        Args:
            text: The raw text string to split.
            
        Returns:
            A list of non-empty text segments.
        """
        if not text.strip():
            return []
            
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            
            if end == len(text):
                split_pos = end
            else:
                split_pos = self._find_split_point(text, start, end)
            # If split_pos is at the very beginning or beyond end, force cut
            if split_pos <= start:
                split_pos = end
                
            chunks.append(text[start:split_pos])
            
            if split_pos == len(text):
                break
                
            # Move start forward with overlap
            next_start = split_pos - self.overlap
            if next_start <= start:
                next_start = split_pos
            start = next_start
            
        return [c for c in chunks if c.strip()]

    def create_chunks(self, text: str, doc_id: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """Splits text into chunks and wraps them in Chunk DTOs.
        
        Args:
            text: The raw text string to split.
            doc_id: The identifier of the source document.
            metadata: Optional dictionary of metadata to tag the chunks with.
            
        Returns:
            A list of Chunk objects ready for embedding and storage.
        """
        text_segments = self.chunk(text)
        chunks = []
        for i, segment in enumerate(text_segments):
            chunks.append(Chunk(
                id=f"{doc_id}_{i}",
                document_id=doc_id,
                chunk_index=i,
                text_content=segment,
                embedding=np.zeros((1,), dtype=np.float32),
                metadata=metadata.copy() if metadata else {}
            ))
        return chunks

    @staticmethod
    def _context_key(markers: Dict[str, Any]) -> Tuple[Any, ...]:
        """Returns structural boundary key so chunks stay grounded to a single section/page."""
        return (
            markers.get("page"),
            markers.get("part"),
            markers.get("chapter"),
            markers.get("article"),
            markers.get("section"),
        )

    @staticmethod
    def _merge_paragraph_markers(para_values: List[str]) -> Optional[str]:
        """Formats a single paragraph number or a start-end range when paragraphs are grouped."""
        clean = [p for p in para_values if p]
        if not clean:
            return None
        if len(clean) == 1 or clean[0] == clean[-1]:
            return clean[0]
        return f"{clean[0]}-{clean[-1]}"

    def create_chunks_from_segments(
        self,
        segments: List[Dict[str, Any]],
        doc_id: str,
        filename: str = "",
    ) -> List[Chunk]:
        """Groups consecutive short paragraphs within the same structural boundary up to chunk_size.

        Prevents paragraph-level fragmentation while preserving accurate citation markers
        and applying overlap across split boundaries.

        Args:
            segments: List of parser output dicts containing 'text' and optional 'markers'.
            doc_id: Document identifier.
            filename: Source filename to attach in chunk metadata.

        Returns:
            List of Chunk DTOs with sequential chunk indices and merged markers.
        """
        chunks: List[Chunk] = []
        buf_texts: List[str] = []
        buf_paras: List[str] = []
        buf_markers: Dict[str, Any] = {}
        buf_key: Optional[Tuple[Any, ...]] = None
        buf_len = 0

        def flush() -> None:
            nonlocal buf_texts, buf_paras, buf_markers, buf_key, buf_len
            if not buf_texts:
                return
            combined = "\n\n".join(buf_texts)
            markers = buf_markers.copy()
            merged_para = self._merge_paragraph_markers(buf_paras)
            if merged_para is not None:
                markers["paragraph"] = merged_para
            meta: Dict[str, Any] = {"markers": markers}
            if filename:
                meta["filename"] = filename

            for piece in self.chunk(combined):
                idx = len(chunks)
                chunks.append(
                    Chunk(
                        id=f"{doc_id}_{idx}",
                        document_id=doc_id,
                        chunk_index=idx,
                        text_content=piece,
                        embedding=np.zeros((1,), dtype=np.float32),
                        metadata={"markers": markers.copy(), **({"filename": filename} if filename else {})},
                    )
                )

            buf_texts = []
            buf_paras = []
            buf_markers = {}
            buf_key = None
            buf_len = 0

        for seg in segments:
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            raw_markers = dict(seg.get("markers") or {})
            seg_key = self._context_key(raw_markers)
            para_val = str(raw_markers.get("paragraph", "")) if "paragraph" in raw_markers else ""

            if buf_texts and seg_key != buf_key:
                flush()

            projected_len = len(text) if not buf_texts else buf_len + 2 + len(text)
            if buf_texts and projected_len > self.chunk_size:
                # Retain tail segment for overlap if it fits with the new segment
                tail_text = buf_texts[-1]
                tail_para = buf_paras[-1] if buf_paras else ""
                prev_markers = buf_markers.copy()
                flush()
                if self.overlap > 0 and len(tail_text) <= self.overlap and len(tail_text) + 2 + len(text) <= self.chunk_size:
                    buf_texts = [tail_text]
                    buf_paras = [tail_para] if tail_para else []
                    buf_markers = prev_markers
                    buf_key = seg_key
                    buf_len = len(tail_text)

            if not buf_texts:
                buf_markers = {k: str(v) for k, v in raw_markers.items()}
                buf_key = seg_key
                buf_len = len(text)
            else:
                buf_len += 2 + len(text)

            buf_texts.append(text)
            if para_val:
                buf_paras.append(para_val)

        flush()
        return chunks
