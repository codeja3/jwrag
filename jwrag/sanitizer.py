from typing import Dict, List, Tuple
from presidio_analyzer import AnalyzerEngine


class DataSanitizer:
    """Detects and replaces PII with reversible placeholders before cloud inference."""

    def __init__(self) -> None:
        self.analyzer = AnalyzerEngine()

    def anonymize_many(self, texts: List[str]) -> Tuple[List[str], Dict[str, str]]:
        """Anonymizes multiple texts using a single shared placeholder namespace.

        Ensures distinct entities across separate strings (e.g., context and query)
        never collide on placeholder names, while identical entity values consistently
        map to the same placeholder.

        Args:
            texts: Sequence of raw text strings to scrub.

        Returns:
            A tuple of (anonymized_texts, placeholder_to_original_mapping).
        """
        mapping: Dict[str, str] = {}
        value_to_placeholder: Dict[Tuple[str, str], str] = {}
        type_counters: Dict[str, int] = {}
        anonymized_texts: List[str] = []

        for text in texts:
            if not text:
                anonymized_texts.append(text)
                continue

            results = self.analyzer.analyze(text=text, language="en")
            # Keep longest non-overlapping spans
            results = sorted(results, key=lambda x: (x.start, -x.end))
            filtered = []
            last_end = -1
            for result in results:
                if result.start >= last_end:
                    filtered.append(result)
                    last_end = result.end

            # Assign placeholders in forward reading order for deterministic numbering
            replacements = []
            for result in filtered:
                entity_type = result.entity_type
                original_value = text[result.start:result.end]
                key = (entity_type, original_value)
                placeholder = value_to_placeholder.get(key)
                if placeholder is None:
                    type_counters[entity_type] = type_counters.get(entity_type, 0) + 1
                    placeholder = f"<{entity_type}_{type_counters[entity_type]}>"
                    value_to_placeholder[key] = placeholder
                    mapping[placeholder] = original_value
                replacements.append((result.start, result.end, placeholder))

            # Apply replacements back-to-front so offsets remain valid
            anon_text = text
            for start, end, placeholder in reversed(replacements):
                anon_text = anon_text[:start] + placeholder + anon_text[end:]
            anonymized_texts.append(anon_text)

        return anonymized_texts, mapping

    def anonymize(self, text: str) -> Tuple[str, Dict[str, str]]:
        """Anonymizes a single string and returns the scrubbed text and restoration mapping."""
        anon_texts, mapping = self.anonymize_many([text])
        return anon_texts[0], mapping

    def deanonymize(self, text: str, mapping: Dict[str, str]) -> str:
        """Restores original values from placeholders."""
        if not mapping or not text:
            return text
        sorted_keys = sorted(mapping.keys(), key=len, reverse=True)
        restored_text = text
        for placeholder in sorted_keys:
            restored_text = restored_text.replace(placeholder, mapping[placeholder])
        return restored_text
