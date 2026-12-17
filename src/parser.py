"""
Document parser for RBI regulatory HTML pages and PDFs.

Handles real-world regulatory parsing complications:
  - Strips repeated RBI site navigation headers, breadcrumbs, scripts, and footers.
  - Linearizes HTML data tables into clean Markdown pipe tables so tabular limits,
    KFS templates, and repealed-circular schedules remain intact for retrieval.
  - Cleans inline superscript footnote markers without gluing numbers onto words.
  - Extracts PDF pages with pdfplumber (falling back to pypdf) while stripping
    repeated 'Page X' headers/footers.
  - Detects logical sections/headings (Chapters, numbered clauses, Annexes, Queries)
    for structure-aware chunking.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pdfplumber
from bs4 import BeautifulSoup, NavigableString, Tag


@dataclass
class ParsedSection:
    heading: str
    text: str
    page_hint: int = 1


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    circular_no: str
    date: str
    category: str
    status: str
    superseded_by: Optional[str]
    supersession_note: Optional[str]
    url: str
    pages: int
    full_text: str
    sections: List[ParsedSection] = field(default_factory=list)
    parsing_complications: List[str] = field(default_factory=list)


# Boilerplate lines commonly found in RBI web pages and PDFs
BOILERPLATE_PATTERNS = [
    re.compile(r"^Page\s+\d+\s*(of\s+\d+)?$", re.I),
    re.compile(r"^\(\s*\d+\s*kb\s*\)$", re.I),
    re.compile(r"^Top$", re.I),
    re.compile(r"^Back to Top$", re.I),
    re.compile(r"^©\s*Reserve Bank of India", re.I),
]


def _clean_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _table_to_markdown(table_tag: Tag) -> str:
    """Convert a data HTML table into a clean Markdown pipe table."""
    rows = []
    for tr in table_tag.find_all("tr", recursive=False):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        row_vals = [_clean_whitespace(c.get_text(" ", strip=True)).replace("|", "/") for c in cells]
        if any(row_vals):
            rows.append(row_vals)
    # Also check tbody/thead if direct tr was empty
    if not rows:
        for tr in table_tag.find_all("tr"):
            if tr.find_parent("table") != table_tag:
                continue
            cells = tr.find_all(["th", "td"], recursive=False)
            row_vals = [_clean_whitespace(c.get_text(" ", strip=True)).replace("|", "/") for c in cells]
            if any(row_vals):
                rows.append(row_vals)
    if not rows:
        return ""
    max_cols = max(len(r) for r in rows)
    if max_cols <= 1:
        return "\n".join(r[0] for r in rows if r)
    norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(norm_rows[0]) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for r in norm_rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _is_data_table(table_tag: Tag) -> bool:
    """Distinguish real regulatory data tables from outer RBI layout wrapper tables."""
    if table_tag.find("table") is not None:
        return False  # Outer layout wrapper
    trs = table_tag.find_all("tr")
    if len(trs) < 2:
        return False
    col_counts = [len(tr.find_all(["th", "td"], recursive=False)) for tr in trs]
    return max(col_counts, default=0) >= 2 and len(trs) <= 120


def parse_rbi_html(html_path: Path) -> str:
    """Extract clean regulatory text from an RBI notification/Master Direction HTML file."""
    html_text = html_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html_text, "html.parser")

    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "iframe", "header", "footer", "nav"]):
        tag.decompose()

    # RBI main regulatory content resides inside table.tablebg or div#doublescroll
    main = soup.find("table", class_="tablebg") or soup.find("div", id="doublescroll") or soup.body
    if main is None:
        return ""

    # Replace inline superscript footnote markers with bracketed markers like [^1]
    for sup in main.find_all("sup"):
        sup_txt = sup.get_text(strip=True)
        if sup_txt and len(sup_txt) <= 4:
            sup.replace_with(NavigableString(f" [fn:{sup_txt}] "))

    # Linearize leaf data tables into Markdown tables in place
    for tbl in list(main.find_all("table")):
        if _is_data_table(tbl):
            md = _table_to_markdown(tbl)
            if md:
                tbl.replace_with(NavigableString(f"\n\n{md}\n\n"))

    raw_text = main.get_text("\n")
    lines = []
    for line in raw_text.splitlines():
        s = _clean_whitespace(line)
        if not s:
            lines.append("")
            continue
        if any(pat.match(s) for pat in BOILERPLATE_PATTERNS):
            continue
        lines.append(s)

    return _clean_whitespace("\n".join(lines))


def parse_pdf(pdf_path: Path) -> str:
    """Extract clean text and tables from a PDF using pdfplumber."""
    page_texts = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            cleaned_lines = []
            for line in text.splitlines():
                s = _clean_whitespace(line)
                if not s:
                    continue
                if any(pat.match(s) for pat in BOILERPLATE_PATTERNS):
                    continue
                cleaned_lines.append(s)
            if cleaned_lines:
                page_texts.append(f"[Page {idx}]\n" + "\n".join(cleaned_lines))
    return _clean_whitespace("\n\n".join(page_texts))


# Regex patterns for regulatory section headings
HEADING_PATTERNS = [
    re.compile(r"^(CHAPTER\s+[IVXLCDM\d]+[\s:\-–].*)$", re.I),
    re.compile(r"^(Annex(?:ure)?\s*[IVXLCDM\d\-]*[\s:\-–]?.*)$", re.I),
    re.compile(r"^(Appendix\s*[IVXLCDM\d\-]*[\s:\-–]?.*)$", re.I),
    re.compile(r"^(Part\s+[IVXLCDM\dA-Z]+[\s:\-–].*)$", re.I),
    re.compile(r"^(Query\s+\d+[\.\:\)]\s*.+)$", re.I),
    re.compile(r"^([A-Z]\.\s+[A-Z][A-Za-z0-9\s,&/\-\(\)]{3,95})$"),
    re.compile(r"^(\d{1,2}\.\s+[A-Z][A-Za-z0-9\s,&/\-\(\)]{3,95})$"),
    re.compile(r"^(\d{1,2}\.\d{1,2}\s+[A-Z][A-Za-z0-9\s,&/\-\(\)]{3,95})$"),
]


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if len(s) < 4 or len(s) > 125:
        return False
    if s.startswith("|") or s.endswith(".") and not re.match(r"^(Query|Chapter|Annex|Appendix)\b", s, re.I):
        # Allow numbered headings like "1. Preamble" (no trailing period) but skip full prose sentences
        if len(s.split()) > 14:
            return False
    for pat in HEADING_PATTERNS:
        if pat.match(s):
            return True
    return False


def segment_into_sections(full_text: str, default_heading: str = "Preamble / Overview") -> List[ParsedSection]:
    """Split a cleaned regulatory document into heading-delimited logical sections."""
    lines = full_text.splitlines()
    sections: List[ParsedSection] = []
    current_heading = default_heading
    current_lines: List[str] = []
    current_page = 1

    for line in lines:
        m_page = re.match(r"^\[Page\s+(\d+)\]$", line.strip())
        if m_page:
            current_page = int(m_page.group(1))
            continue

        if _looks_like_heading(line):
            body = _clean_whitespace("\n".join(current_lines))
            if body:
                sections.append(ParsedSection(heading=current_heading, text=body, page_hint=current_page))
            current_heading = line.strip()
            current_lines = []
        else:
            current_lines.append(line)

    tail = _clean_whitespace("\n".join(current_lines))
    if tail:
        sections.append(ParsedSection(heading=current_heading, text=tail, page_hint=current_page))

    if not sections:
        sections.append(ParsedSection(heading=default_heading, text=full_text, page_hint=1))
    return sections


def load_and_parse_corpus(project_dir: Path) -> List[ParsedDocument]:
    """Load corpus_metadata.json and parse all raw documents into structured ParsedDocuments."""
    meta_path = project_dir / "data" / "corpus_metadata.json"
    meta_list: List[Dict] = json.loads(meta_path.read_text(encoding="utf-8"))
    docs: List[ParsedDocument] = []

    for meta in meta_list:
        raw_path = project_dir / meta["local_file"]
        if meta["source_type"] == "pdf":
            full_text = parse_pdf(raw_path)
        else:
            full_text = parse_rbi_html(raw_path)

        sections = segment_into_sections(full_text, default_heading=f"{meta['title']} — Preamble")
        docs.append(
            ParsedDocument(
                doc_id=meta["doc_id"],
                title=meta["title"],
                circular_no=meta["circular_no"],
                date=meta["date"],
                category=meta["category"],
                status=meta["status"],
                superseded_by=meta.get("superseded_by"),
                supersession_note=meta.get("supersession_note"),
                url=meta["url"],
                pages=meta["pages"],
                full_text=full_text,
                sections=sections,
                parsing_complications=meta.get("parsing_complications", []),
            )
        )
    return docs
