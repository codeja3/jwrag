from collections import Counter
from pathlib import Path
import re
from typing import Any, Dict, List
import pypdf
from loguru import logger
from jwrag.interfaces import IDocumentParser

# Pre-compiled regular expressions for multi-discipline document parsing
_NUM_PARA_RE = re.compile(r'^(?:¶\s*)?(\d+)\.\s+')
_PAREN_PARA_RE = re.compile(r'^\(([0-9]+|[a-z])\)\s+')
_HEADING_SPLIT_RE = re.compile(
    r'^(?:#+\s*)?(?:CHAPTER|PART|ARTICLE|SECTION|CLAUSE|APPENDIX|§)\s+',
    re.IGNORECASE,
)
_CHAPTER_RE = re.compile(r'(?:^|\n)(?:#+\s*)?(?:Chapter|CHAPTER)\s+([0-9IVXLCDMivxlcdm]+)\b', re.IGNORECASE)
_PART_RE = re.compile(r'(?:^|\n)(?:#+\s*)?(?:Part|PART)\s+([0-9IVXLCDMivxlcdm]+)\b', re.IGNORECASE)
_ARTICLE_RE = re.compile(r'(?:^|\n)(?:#+\s*)?(?:Article|ARTICLE|Art\.)\s+([0-9IVXLCDMivxlcdm]+(?:\.[0-9]+)*)\b', re.IGNORECASE)
_SECTION_RE = re.compile(r'(?:^|\n)(?:#+\s*)?(?:Section|SECTION|§)\s*([0-9]+(?:\.[0-9]+)*)', re.IGNORECASE)
_PRINTED_PAGE_RE = re.compile(r'^(?:Page\s*)?(\d+|[ivxlc]+)$', re.IGNORECASE)
_INDEX_ENTRY_RE = re.compile(r'^([A-Za-z]+(?:[ \t]+[A-Za-z]+){0,2})[ \t]*(?:\.+|,|[ \t])[ \t]*(\d+)$', re.MULTILINE)
_FM_PATTERNS = (
    re.compile(
        r'©\s*\d{4}|Copyright\s+©?\s*\d{4}|All rights reserved|ISBN\b|ISSN\b|Published by|Library of Congress',
        re.IGNORECASE,
    ),
    re.compile(r'^\s*(?:Table of Contents|Contents)\s*$', re.IGNORECASE | re.MULTILINE),
    re.compile(
        r'^\s*(?:Preface|Foreword|Abstract|Executive Summary|Acknowledgments?|Introduction)\s*$',
        re.IGNORECASE | re.MULTILINE,
    ),
)
_BODY_START_RE = re.compile(r'(?:^|\n)\s*(?:CHAPTER|PART|ARTICLE)\s+(?:1|I)\b', re.IGNORECASE)
_INDEX_STOPWORDS = frozenset({"the", "and", "for", "see", "also", "page", "pages", "index", "with", "from"})


def int_to_roman(n: int) -> str:
    """Converts a positive integer to lowercase Roman numeral."""
    if n <= 0:
        return str(n)
    val = (1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1)
    syms = ("m", "cm", "d", "cd", "c", "xc", "l", "xl", "x", "ix", "v", "iv", "i")
    roman_num = []
    for v, s in zip(val, syms):
        count, n = divmod(n, v)
        if count:
            roman_num.append(s * count)
    return "".join(roman_num)


def split_paragraphs(text: str) -> List[str]:
    """Splits raw text into distinct paragraphs using blank lines and structural markers."""
    text = text.replace('\xa0', ' ')
    lines = text.split('\n')
    paragraphs: List[str] = []
    current_para: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_para:
                paragraphs.append('\n'.join(current_para))
                current_para = []
            continue

        if (
            _NUM_PARA_RE.match(stripped)
            or _PAREN_PARA_RE.match(stripped)
            or _HEADING_SPLIT_RE.match(stripped)
        ) and current_para:
            paragraphs.append('\n'.join(current_para))
            current_para = []

        current_para.append(stripped)

    if current_para:
        paragraphs.append('\n'.join(current_para))
    return [p for p in paragraphs if p.strip()]


def extract_paragraph_number(paragraph: str, fallback_index: int) -> str:
    """Extracts explicit printed paragraph numbers if present, otherwise returns fallback index."""
    stripped = paragraph.strip()
    m = _NUM_PARA_RE.match(stripped)
    if m:
        return m.group(1)
    m_paren = _PAREN_PARA_RE.match(stripped)
    if m_paren:
        return f"({m_paren.group(1)})"
    return str(fallback_index)


def _update_structural_markers(
    paragraph: str,
    state: Dict[str, str],
) -> None:
    """Updates active structural markers (part, chapter, article, section) from a paragraph."""
    part_match = _PART_RE.search(paragraph)
    if part_match:
        state["part"] = part_match.group(1)
        state.pop("section", None)

    ch_match = _CHAPTER_RE.search(paragraph)
    if ch_match:
        state["chapter"] = ch_match.group(1)
        state.pop("section", None)

    art_match = _ARTICLE_RE.search(paragraph)
    if art_match:
        state["article"] = art_match.group(1)
        state.pop("section", None)

    sec_match = _SECTION_RE.search(paragraph)
    if sec_match:
        state["section"] = sec_match.group(1)


class TextMarkdownParser(IDocumentParser):
    """Parser for standard text (.txt) and Markdown (.md) files."""

    SUPPORTED_EXTENSIONS = {".txt", ".md"}

    def can_parse(self, filepath: Path) -> bool:
        """Checks if the file extension is supported."""
        return filepath.suffix.lower() in self.SUPPORTED_EXTENSIONS

    def extract_text_with_metadata(self, filepath: Path) -> List[Dict[str, Any]]:
        """Extracts raw text from a text or markdown file, tagging paragraphs and structure."""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()

            paragraphs = split_paragraphs(text)
            extracted: List[Dict[str, Any]] = []
            structural_state: Dict[str, str] = {}

            for i, p in enumerate(paragraphs):
                _update_structural_markers(p, structural_state)
                para_num = extract_paragraph_number(p, i + 1)
                markers: Dict[str, str] = {
                    "page": "1",
                    "paragraph": para_num,
                    **structural_state,
                }
                extracted.append({
                    "text": p,
                    "markers": markers,
                })

            logger.info(f"Successfully parsed text/markdown file: {filepath} ({len(extracted)} paragraphs)")
            return extracted
        except Exception as e:
            logger.error(f"Failed to parse text/markdown file {filepath}: {e}")
            raise


class PdfParser(IDocumentParser):
    """Parser for searchable PDF files using pypdf."""

    SUPPORTED_EXTENSIONS = {".pdf"}

    def can_parse(self, filepath: Path) -> bool:
        """Checks if the file extension is supported."""
        return filepath.suffix.lower() in self.SUPPORTED_EXTENSIONS

    def _has_native_page_labels(self, reader: pypdf.PdfReader) -> bool:
        """Checks if the PDF metadata contains explicit /PageLabels or non-trivial custom labels."""
        try:
            root = getattr(reader, "root_object", {})
            if root and "/PageLabels" in root:
                return True
            trailer = getattr(reader, "trailer", {})
            if trailer:
                root_dict = trailer.get("/Root", {})
                if isinstance(root_dict, dict) and "/PageLabels" in root_dict:
                    return True
            page_labels = getattr(reader, "page_labels", [])
            if page_labels and len(reader.pages) > 0:
                default_labels = [str(i + 1) for i in range(len(reader.pages))]
                if list(page_labels) != default_labels:
                    return True
        except Exception:
            pass
        return False

    def _extract_printed_page_number(self, text: str) -> str:
        """Heuristically scans header/footer for page numbers."""
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        if not lines:
            return ""

        match_top = _PRINTED_PAGE_RE.match(lines[0])
        if match_top:
            return match_top.group(1)

        if len(lines) > 1:
            match_bottom = _PRINTED_PAGE_RE.match(lines[-1])
            if match_bottom:
                return match_bottom.group(1)

        return ""

    def _calibrate_page_offset(self, reader: pypdf.PdfReader) -> int:
        """Attempts to find a subject index, sample terms, and calculate the body page offset."""
        num_pages = len(reader.pages)
        if num_pages < 5:
            return 0

        start_index_scan = max(0, int(num_pages * 0.8))
        index_text_parts: List[str] = []
        for i in range(start_index_scan, num_pages):
            t = reader.pages[i].extract_text() or ""
            if "index" in t.lower():
                index_text_parts.append(t)

        if not index_text_parts:
            return 0

        index_text = "\n".join(index_text_parts)
        raw_matches = _INDEX_ENTRY_RE.findall(index_text)
        matches = [
            (term.strip(), int(page_str))
            for term, page_str in raw_matches
            if len(term.strip()) >= 4 and term.strip().lower() not in _INDEX_STOPWORDS and int(page_str) > 0
        ]
        if not matches:
            return 0

        offsets: List[int] = []
        page_texts: Dict[int, str] = {}

        for term_clean, printed_page in matches[:10]:
            term_lower = term_clean.lower()
            # Restrict search to body pages before the subject index section
            search_limit = min(printed_page + 100, start_index_scan)
            for abs_page in range(search_limit):
                if abs_page not in page_texts:
                    page_texts[abs_page] = (reader.pages[abs_page].extract_text() or "").lower()

                if term_lower in page_texts[abs_page]:
                    offset = abs_page - (printed_page - 1)
                    if offset >= 0:
                        offsets.append(offset)
                        break

        if offsets:
            most_common_offset, count = Counter(offsets).most_common(1)[0]
            min_required = 1 if len(matches) == 1 else 2
            if count >= min_required:
                return most_common_offset
        return 0

    def _detect_frontmatter_offset(self, reader: pypdf.PdfReader) -> int:
        """Detects the page index where body content begins after publisher front matter."""
        num_pages = len(reader.pages)
        found_frontmatter = False

        for i in range(min(15, num_pages)):
            text = (reader.pages[i].extract_text() or '').replace('\xa0', ' ')
            if any(p.search(text) for p in _FM_PATTERNS):
                found_frontmatter = True
            if _BODY_START_RE.search(text):
                if found_frontmatter:
                    return i
                break
        return 0

    def extract_text_with_metadata(self, filepath: Path) -> List[Dict[str, Any]]:
        """Extracts text paragraphs and calibrated location markers from a searchable PDF."""
        extracted_pages: List[Dict[str, Any]] = []
        try:
            with open(filepath, "rb") as f:
                reader = pypdf.PdfReader(f)
                has_native_labels = self._has_native_page_labels(reader)
                page_labels = getattr(reader, "page_labels", []) if has_native_labels else []
                calibration_offset = self._calibrate_page_offset(reader)
                fm_offset = self._detect_frontmatter_offset(reader)
                effective_offset = calibration_offset if calibration_offset > 0 else fm_offset

                structural_state: Dict[str, str] = {}

                for page_num in range(len(reader.pages)):
                    page = reader.pages[page_num]
                    text = page.extract_text()

                    # 1. Native PDF labels
                    if page_labels and page_num < len(page_labels):
                        page_label = str(page_labels[page_num])
                    # 2. Index-based or front-matter calibration
                    elif effective_offset > 0:
                        if page_num < effective_offset:
                            page_label = int_to_roman(page_num + 1)
                        else:
                            page_label = str(page_num - effective_offset + 1)
                    # 3. Heuristic header/footer extraction
                    elif text and (printed := self._extract_printed_page_number(text)):
                        page_label = printed
                    # 4. Fallback to 1-indexed page number
                    else:
                        page_label = str(page_num + 1)

                    if text:
                        paragraphs = split_paragraphs(text)
                        for i, p in enumerate(paragraphs):
                            _update_structural_markers(p, structural_state)
                            para_num = extract_paragraph_number(p, i + 1)
                            markers: Dict[str, str] = {
                                "page": page_label,
                                "paragraph": para_num,
                                **structural_state,
                            }
                            extracted_pages.append({
                                "text": p,
                                "markers": markers,
                            })
            logger.info(
                f"Successfully parsed PDF file: {filepath} "
                f"({len(extracted_pages)} paragraphs extracted from {len(reader.pages)} pages)"
            )
        except Exception as e:
            logger.error(f"Failed to parse PDF file {filepath}: {e}")
            raise

        return extracted_pages
