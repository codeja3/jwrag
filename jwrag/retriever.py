from typing import Dict, List, Set
from jwrag.models import Chunk, DocumentMetadata


class JudgmentRetriever:
    """Deterministic zero-parameter retrieval pruning, cross-doc balancing, and binary precedence tagging."""

    @staticmethod
    def collapse_neighbor_chunks(
        chunks: List[Chunk],
        max_per_doc: int = 6,
        neighbor_distance: int = 1,
    ) -> List[Chunk]:
        """Drops immediately adjacent chunks within the same document and applies a soft per-doc ceiling.

        Args:
            chunks: Ranked candidate chunks from vector search (e.g., top-50).
            max_per_doc: Soft ceiling on chunks kept per document prior to Stage-1 relevance gating.
            neighbor_distance: Minimum chunk_index separation required within the same document.

        Returns:
            Pruned list of distinct, non-adjacent candidate chunks preserving input ranking order.
        """
        selected: List[Chunk] = []
        selected_indices_by_doc: Dict[str, List[int]] = {}

        for chunk in chunks:
            doc_indices = selected_indices_by_doc.setdefault(chunk.document_id, [])
            if len(doc_indices) >= max_per_doc:
                continue
            if any(abs(chunk.chunk_index - prev_idx) <= neighbor_distance for prev_idx in doc_indices):
                continue
            doc_indices.append(chunk.chunk_index)
            selected.append(chunk)

        return selected

    @staticmethod
    def _tag_chunk(chunk: Chunk, doc_meta: DocumentMetadata | None) -> Chunk:
        """Returns a new Chunk DTO enriched with binary precedence metadata."""
        meta = chunk.metadata.copy() if chunk.metadata else {}
        if doc_meta is not None:
            meta["precedence_tier"] = doc_meta.precedence_tier
            meta["precedence_label"] = doc_meta.precedence_label
            meta["is_authoritative"] = doc_meta.is_authoritative
            meta["is_recent"] = doc_meta.is_recent
            if doc_meta.publication_year is not None:
                meta["publication_year"] = doc_meta.publication_year
        else:
            meta.setdefault("precedence_tier", 0)
            meta.setdefault("precedence_label", "Standard")
            meta.setdefault("is_authoritative", False)
            meta.setdefault("is_recent", False)

        return Chunk(
            id=chunk.id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            text_content=chunk.text_content,
            embedding=chunk.embedding,
            metadata=meta,
        )

    @classmethod
    def balance_and_tag_precedence(
        cls,
        chunks: List[Chunk],
        docs_by_id: Dict[str, DocumentMetadata],
        max_per_doc: int = 2,
        max_total: int = 10,
    ) -> List[Chunk]:
        """Balances relevant passages across documents, backfills if needed, and orders by binary precedence.

        Binary precedence hierarchy:
            Authority+Recency (3) > Authority (2) > Recency (1) > Standard (0)

        Args:
            chunks: Relevant candidate chunks surviving Stage-1 gating.
            docs_by_id: Mapping of document_id -> DocumentMetadata.
            max_per_doc: Primary per-document slot cap for cross-document balance.
            max_total: Target maximum number of chunks forwarded to Stage-2 conflict detection.

        Returns:
            Balanced, precedence-tagged chunks ordered by descending precedence tier
            (breaking ties by original retrieval order).
        """
        if not chunks or max_total <= 0:
            return []

        tagged_with_rank = [
            (idx, cls._tag_chunk(chunk, docs_by_id.get(chunk.document_id)))
            for idx, chunk in enumerate(chunks)
        ]

        # Group by document_id preserving retrieval order within each doc
        buckets: Dict[str, List[tuple[int, Chunk]]] = {}
        doc_order: List[str] = []
        for item in tagged_with_rank:
            did = item[1].document_id
            if did not in buckets:
                buckets[did] = []
                doc_order.append(did)
            buckets[did].append(item)

        # Prioritize documents by highest binary precedence tier, then earliest retrieval rank
        doc_order.sort(
            key=lambda did: (
                -buckets[did][0][1].metadata["precedence_tier"],
                buckets[did][0][0],
            )
        )

        chosen: List[tuple[int, Chunk]] = []
        chosen_ids: Set[str] = set()

        # Round-robin up to max_per_doc per document so every distinct source gets fair representation
        for round_idx in range(max_per_doc):
            for did in doc_order:
                if len(chosen) >= max_total:
                    break
                if round_idx < len(buckets[did]):
                    rank_idx, chunk = buckets[did][round_idx]
                    chosen.append((rank_idx, chunk))
                    chosen_ids.add(chunk.id)
            if len(chosen) >= max_total:
                break

        # Backfill remaining slots (e.g., single-document corpora) without starving context
        if len(chosen) < max_total:
            for rank_idx, chunk in tagged_with_rank:
                if len(chosen) >= max_total:
                    break
                if chunk.id not in chosen_ids:
                    chosen.append((rank_idx, chunk))
                    chosen_ids.add(chunk.id)

        # Final stable ordering: highest binary precedence first, then original retrieval order
        chosen.sort(key=lambda pair: (-pair[1].metadata["precedence_tier"], pair[0]))
        return [chunk for _, chunk in chosen]
