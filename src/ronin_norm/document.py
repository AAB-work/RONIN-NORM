from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

from docx import Document as DocxDocument
from pypdf import PdfReader

from ronin_norm.schemas import IssueCandidate, SourceDocument


PDF_SUFFIXES = {".pdf"}
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".log", ".rst"}
DOCX_SUFFIXES = {".docx"}

NUMBERED_ITEM_RE = re.compile(
    r"^\s*(?P<marker>(?:\d{1,4}(?:\.\d{1,4}){0,5}|[IVXLC]{1,8}|[А-ЯA-Z])[.)]|(?:пункт|п\.?)\s+\d+(?:\.\d+)*)\s+",
    re.IGNORECASE,
)
PAGE_NUMBER_RE = re.compile(r"^\s*(?:стр\.\s*)?\d{1,4}\s*$", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
NUMERIC_MARKER_RE = re.compile(r"^(?P<number>\d{1,4}(?:\.\d{1,4}){0,5})(?P<suffix>[.)])$")
ROMAN_MARKER_RE = re.compile(r"^(?P<roman>[IVXLC]{1,8})(?P<suffix>[.)])$", re.IGNORECASE)
ALPHA_MARKER_RE = re.compile(r"^(?P<alpha>[А-ЯA-Z])(?P<suffix>[.)])$", re.IGNORECASE)
POINT_MARKER_RE = re.compile(r"^(?P<lemma>пункт|п\.?)\s+(?P<number>\d+(?:\.\d+)*)$", re.IGNORECASE)
CYRILLIC_ALPHABET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЫЭЮЯ"
LATIN_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True, slots=True)
class MarkerInfo:
    line_index: int
    raw_marker: str
    family: str
    kind: str
    depth: int
    order_key: tuple[int, ...] | int


@dataclass(slots=True)
class SplitDiagnostics:
    strategy: str
    candidate_count: int
    potential_marker_count: int = 0
    accepted_marker_count: int = 0
    rejected_marker_count: int = 0
    selected_family: str | None = None


@dataclass(slots=True)
class SplitResult:
    issues: list[IssueCandidate]
    diagnostics: SplitDiagnostics


def load_document(path: Path) -> SourceDocument:
    suffix = path.suffix.casefold()
    if suffix in PDF_SUFFIXES:
        pages = _read_pdf_pages(path)
        text = "\n\n".join(pages)
        return SourceDocument(filename=path.name, text=clean_extracted_text(text), page_count=len(pages))
    if suffix in DOCX_SUFFIXES:
        doc = DocxDocument(path)
        text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
        return SourceDocument(filename=path.name, text=clean_extracted_text(text))
    if suffix in TEXT_SUFFIXES or not suffix:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return SourceDocument(filename=path.name, text=clean_extracted_text(text))
    raise ValueError(f"Unsupported file type: {path.suffix}")


def clean_extracted_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    normalized = normalized.replace("\x00", "")
    normalized = re.sub(r"(?<=\w)-\n(?=\w)", "", normalized)
    normalized = re.sub(r"\n[ \t]+", "\n", normalized)
    lines = [WHITESPACE_RE.sub(" ", line).strip() for line in normalized.splitlines()]
    cleaned_lines = [line for line in lines if line and not PAGE_NUMBER_RE.match(line)]
    return MULTI_BLANK_RE.sub("\n\n", "\n".join(cleaned_lines)).strip()


def split_issue_candidates(text: str, max_issue_chars: int = 1800) -> list[IssueCandidate]:
    return split_issue_candidates_with_diagnostics(text, max_issue_chars=max_issue_chars).issues


def split_issue_candidates_with_diagnostics(text: str, max_issue_chars: int = 1800) -> SplitResult:
    candidates, markers, accepted_lines, selected_family = _split_numbered_items(text)
    if len(candidates) >= 2:
        merged = _merge_long_items(candidates, max_issue_chars=max_issue_chars)
        return SplitResult(
            issues=merged,
            diagnostics=SplitDiagnostics(
                strategy="numbered",
                candidate_count=len(merged),
                potential_marker_count=len(markers),
                accepted_marker_count=len(accepted_lines),
                rejected_marker_count=max(len(markers) - len(accepted_lines), 0),
                selected_family=selected_family,
            ),
        )
    paragraphs = _paragraph_candidates(text, max_issue_chars=max_issue_chars)
    return SplitResult(
        issues=paragraphs,
        diagnostics=SplitDiagnostics(
            strategy="paragraph",
            candidate_count=len(paragraphs),
            potential_marker_count=len(markers),
            accepted_marker_count=len(accepted_lines),
            rejected_marker_count=max(len(markers) - len(accepted_lines), 0),
            selected_family=selected_family,
        ),
    )


def _split_numbered_items(text: str) -> tuple[list[IssueCandidate], list[MarkerInfo], set[int], str | None]:
    raw_lines = text.splitlines()
    markers = _collect_marker_candidates(raw_lines)
    selected_family, accepted_lines = _select_split_markers(markers)
    if not accepted_lines:
        return [], markers, accepted_lines, selected_family

    items: list[IssueCandidate] = []
    current_marker: str | None = None
    current_lines: list[str] = []

    for line_index, raw_line in enumerate(raw_lines):
        line = raw_line.strip()
        if not line:
            if current_lines:
                current_lines.append("")
            continue
        if line_index in accepted_lines:
            match = NUMBERED_ITEM_RE.match(line)
            if match:
                if current_lines:
                    items.append(_build_candidate(len(items) + 1, current_marker, current_lines))
                current_marker = match.group("marker")
                current_lines = [line]
                continue
        if current_lines:
            current_lines.append(line)

    if current_lines:
        items.append(_build_candidate(len(items) + 1, current_marker, current_lines))

    filtered = [item for item in items if len(item.raw_text) >= 30]
    return filtered, markers, accepted_lines, selected_family


def _collect_marker_candidates(lines: list[str]) -> list[MarkerInfo]:
    markers: list[MarkerInfo] = []
    for line_index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        match = NUMBERED_ITEM_RE.match(line)
        if not match:
            continue
        marker = _parse_marker(match.group("marker"), line_index)
        if marker is not None:
            markers.append(marker)
    return markers


def _select_split_markers(markers: list[MarkerInfo]) -> tuple[str | None, set[int]]:
    if len(markers) < 2:
        return None, set()

    families: dict[str, list[MarkerInfo]] = {}
    for marker in markers:
        families.setdefault(marker.family, []).append(marker)

    best_family: str | None = None
    best_group: list[MarkerInfo] = []
    best_score = float("-inf")
    best_allow_sparse = False

    for family, group in families.items():
        score, allow_sparse = _marker_family_score(group)
        if score <= best_score:
            continue
        best_family = family
        best_group = group
        best_score = score
        best_allow_sparse = allow_sparse

    if best_family is None or best_score == float("-inf"):
        return None, set()

    if best_allow_sparse:
        return best_family, {marker.line_index for marker in best_group}

    accepted: set[int] = set()
    for index, marker in enumerate(best_group):
        prev_marker = best_group[index - 1] if index > 0 else None
        next_marker = best_group[index + 1] if index + 1 < len(best_group) else None
        if prev_marker is not None and _markers_are_sequential(prev_marker, marker):
            accepted.add(marker.line_index)
            continue
        if next_marker is not None and _markers_are_sequential(marker, next_marker):
            accepted.add(marker.line_index)

    if len(accepted) < 2:
        return None, set()
    return best_family, accepted


def _marker_family_score(markers: list[MarkerInfo]) -> tuple[float, bool]:
    count = len(markers)
    if count < 2:
        return float("-inf"), False

    sequential_pairs = sum(
        1 for left, right in zip(markers, markers[1:], strict=False) if _markers_are_sequential(left, right)
    )
    prototype = markers[0]
    depth_penalty = 0.35 * max(prototype.depth - 1, 0)
    kind_penalty = 1.0 if prototype.kind == "point" else 0.0

    if sequential_pairs == 0:
        allow_sparse = prototype.kind == "numeric" and prototype.depth == 1 and count >= 4
        if not allow_sparse:
            return float("-inf"), False
        return float(count) - depth_penalty - kind_penalty, True

    score = float(count + sequential_pairs * 3) - depth_penalty - kind_penalty
    return score, False


def _parse_marker(marker: str, line_index: int) -> MarkerInfo | None:
    numeric_match = NUMERIC_MARKER_RE.match(marker)
    if numeric_match:
        parts = tuple(int(part) for part in numeric_match.group("number").split("."))
        suffix = numeric_match.group("suffix")
        return MarkerInfo(
            line_index=line_index,
            raw_marker=marker,
            family=f"numeric:{len(parts)}:{suffix}",
            kind="numeric",
            depth=len(parts),
            order_key=parts,
        )

    roman_match = ROMAN_MARKER_RE.match(marker)
    if roman_match:
        value = _roman_to_int(roman_match.group("roman"))
        if value is None:
            return None
        suffix = roman_match.group("suffix")
        return MarkerInfo(
            line_index=line_index,
            raw_marker=marker,
            family=f"roman:{suffix}",
            kind="roman",
            depth=1,
            order_key=value,
        )

    alpha_match = ALPHA_MARKER_RE.match(marker)
    if alpha_match:
        script, value = _alpha_index(alpha_match.group("alpha"))
        if value is None:
            return None
        suffix = alpha_match.group("suffix")
        return MarkerInfo(
            line_index=line_index,
            raw_marker=marker,
            family=f"alpha:{script}:{suffix}",
            kind="alpha",
            depth=1,
            order_key=value,
        )

    point_match = POINT_MARKER_RE.match(marker)
    if point_match:
        parts = tuple(int(part) for part in point_match.group("number").split("."))
        return MarkerInfo(
            line_index=line_index,
            raw_marker=marker,
            family=f"point:{len(parts)}",
            kind="point",
            depth=len(parts),
            order_key=parts,
        )
    return None


def _markers_are_sequential(left: MarkerInfo, right: MarkerInfo) -> bool:
    if left.family != right.family:
        return False
    if isinstance(left.order_key, tuple) and isinstance(right.order_key, tuple):
        if len(left.order_key) != len(right.order_key):
            return False
        return left.order_key[:-1] == right.order_key[:-1] and right.order_key[-1] == left.order_key[-1] + 1
    if isinstance(left.order_key, int) and isinstance(right.order_key, int):
        return right.order_key == left.order_key + 1
    return False


def _roman_to_int(value: str) -> int | None:
    digits = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    prev = 0
    for char in reversed(value.upper()):
        current = digits.get(char)
        if current is None:
            return None
        if current < prev:
            total -= current
        else:
            total += current
            prev = current
    return total


def _alpha_index(value: str) -> tuple[str, int | None]:
    letter = value.upper().replace("Ё", "Е")
    if letter in CYRILLIC_ALPHABET:
        return "cyr", CYRILLIC_ALPHABET.index(letter) + 1
    if letter in LATIN_ALPHABET:
        return "lat", LATIN_ALPHABET.index(letter) + 1
    return "other", None


def _build_candidate(index: int, marker: str | None, lines: list[str]) -> IssueCandidate:
    text = "\n".join(line for line in lines if line).strip()
    return IssueCandidate(issue_id=f"issue-{index:04d}", source_ref=marker, raw_text=text)


def _paragraph_candidates(text: str, max_issue_chars: int) -> list[IssueCandidate]:
    paragraphs = [chunk.strip() for chunk in re.split(r"\n\s*\n", text) if chunk.strip()]
    if not paragraphs:
        return []
    items: list[IssueCandidate] = []
    buffer: list[str] = []
    current_size = 0
    for paragraph in paragraphs:
        if buffer and current_size + len(paragraph) > max_issue_chars:
            joined = "\n\n".join(buffer).strip()
            items.append(IssueCandidate(issue_id=f"issue-{len(items) + 1:04d}", raw_text=joined))
            buffer = [paragraph]
            current_size = len(paragraph)
            continue
        buffer.append(paragraph)
        current_size += len(paragraph)
    if buffer:
        joined = "\n\n".join(buffer).strip()
        items.append(IssueCandidate(issue_id=f"issue-{len(items) + 1:04d}", raw_text=joined))
    return [item for item in items if len(item.raw_text) >= 120]


def _merge_long_items(candidates: list[IssueCandidate], max_issue_chars: int) -> list[IssueCandidate]:
    merged: list[IssueCandidate] = []
    for candidate in candidates:
        if len(candidate.raw_text) <= max_issue_chars:
            merged.append(candidate)
            continue
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", candidate.raw_text) if part.strip()]
        if not paragraphs:
            merged.append(candidate)
            continue
        current: list[str] = []
        current_size = 0
        chunk_index = 1
        for paragraph in paragraphs:
            if current and current_size + len(paragraph) > max_issue_chars:
                merged.append(
                    IssueCandidate(
                        issue_id=f"{candidate.issue_id}-part-{chunk_index}",
                        source_ref=candidate.source_ref,
                        raw_text="\n\n".join(current),
                    )
                )
                chunk_index += 1
                current = [paragraph]
                current_size = len(paragraph)
                continue
            current.append(paragraph)
            current_size += len(paragraph)
        if current:
            merged.append(
                IssueCandidate(
                    issue_id=f"{candidate.issue_id}-part-{chunk_index}",
                    source_ref=candidate.source_ref,
                    raw_text="\n\n".join(current),
                )
            )
    return merged


def _read_pdf_pages(path: Path) -> list[str]:
    reader = PdfReader(str(path))
    pages = [clean_extracted_text(page.extract_text() or "") for page in reader.pages]
    repeated_lines = _detect_repeated_page_lines(pages)
    if not repeated_lines:
        return pages
    cleaned_pages: list[str] = []
    for page in pages:
        page_lines = [line for line in page.splitlines() if line not in repeated_lines]
        cleaned_pages.append("\n".join(page_lines).strip())
    return cleaned_pages


def _detect_repeated_page_lines(pages: list[str]) -> set[str]:
    if len(pages) < 4:
        return set()
    samples: list[str] = []
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        if not lines:
            continue
        samples.extend(lines[:2])
        samples.extend(lines[-2:])
    counts = Counter(samples)
    threshold = max(3, int(len(pages) * 0.35))
    return {line for line, count in counts.items() if count >= threshold and len(line) >= 5}
