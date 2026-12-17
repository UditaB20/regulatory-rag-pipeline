"""
Dual chunking strategies for regulatory documents:
  1. Fixed-size word/token window with overlap (baseline).
  2. Section-heading-aware chunking that respects regulatory structure & Markdown tables.

Every chunk preserves:
  - chunk_id, doc_id, doc_title, circular_no, date, section_heading,
    status ('active' | 'superseded'), superseded_by, supersession_note, strategy.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from src.parser import ParsedDocument


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    circular_no: str
    date: str
    section_heading: str
    status: str
    superseded_by: Optional[str]
    supersession_note: Optional[str]
    strategy: str
    text: str
    word_count: int

    def to_dict(self) -> Dict:
        return asdict(self)


def _split_paragraphs_preserving_tables(text: str) -> List[str]:
    """Split text into atomic blocks while keeping Markdown tables intact."""
    blocks: List[str] = []
    buf: List[str] = []
    in_table = False

    for line in text.splitlines():
        is_tbl_line = line.strip().startswith("|")
        if is_tbl_line:
            if not in_table and buf:
                blocks.append("\n".join(buf).strip())
                buf = []
            in_table = True
            buf.append(line)
        else:
            if in_table:
                blocks.append("\n".join(buf).strip())
                buf = []
                in_table = False
            if line.strip() == "":
                if buf:
                    blocks.append("\n".join(buf).strip())
                    buf = []
            else:
                buf.append(line)

    if buf:
        blocks.append("\n".join(buf).strip())
    return [b for b in blocks if b]


def chunk_fixed_overlap(
    docs: List[ParsedDocument],
    chunk_words: int = 320,
    overlap_words: int = 64,
) -> List[Chunk]:
    """
    Strategy A: Fixed-size sliding window chunking (~420 tokens, ~20% overlap).
    Still tracks the nearest preceding section heading for every chunk.
    """
    chunks: List[Chunk] = []
    for doc in docs:
        # Build flat token stream with section heading tracking
        tagged_words: List[tuple[str, str]] = []
        for sec in doc.sections:
            sec_text = f"{sec.heading}\n{sec.text}"
            for w in sec_text.split():
                tagged_words.append((w, sec.heading))

        if not tagged_words:
            continue

        step = max(1, chunk_words - overlap_words)
        idx = 0
        c_num = 1
        while idx < len(tagged_words):
            window = tagged_words[idx : idx + chunk_words]
            if not window:
                break
            text = " ".join(w for w, _ in window)
            # Dominant / starting section heading in this window
            heading = window[0][1]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_F{c_num:03d}",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    circular_no=doc.circular_no,
                    date=doc.date,
                    section_heading=heading,
                    status=doc.status,
                    superseded_by=doc.superseded_by,
                    supersession_note=doc.supersession_note,
                    strategy="fixed",
                    text=text,
                    word_count=len(window),
                )
            )
            c_num += 1
            if idx + chunk_words >= len(tagged_words):
                break
            idx += step
    return chunks


def chunk_section_aware(
    docs: List[ParsedDocument],
    max_words: int = 360,
    min_words: int = 60,
    overlap_sentences: int = 1,
) -> List[Chunk]:
    """
    Strategy B: Structure/section-heading-aware chunking.
    - Keeps each regulatory section under its true heading.
    - Keeps Markdown tables unbroken inside a chunk whenever possible.
    - Prepends lightweight document + section header context to each chunk
      so dense and BM25 retrievers benefit from hierarchical context.
    - Splits oversized sections on paragraph/sentence boundaries with 1-sentence overlap.
    """
    chunks: List[Chunk] = []
    for doc in docs:
        c_num = 1
        for sec in doc.sections:
            blocks = _split_paragraphs_preserving_tables(sec.text)
            if not blocks:
                continue

            current_blocks: List[str] = []
            current_wc = 0

            def flush(buf_blocks: List[str]):
                nonlocal c_num
                body = "\n\n".join(buf_blocks).strip()
                if not body:
                    return
                enriched = f"[{doc.title} | Date: {doc.date} | Section: {sec.heading}]\n{body}"
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}_S{c_num:03d}",
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        circular_no=doc.circular_no,
                        date=doc.date,
                        section_heading=sec.heading,
                        status=doc.status,
                        superseded_by=doc.superseded_by,
                        supersession_note=doc.supersession_note,
                        strategy="section",
                        text=enriched,
                        word_count=len(enriched.split()),
                    )
                )
                c_num += 1

            for blk in blocks:
                blk_wc = len(blk.split())
                # If a single non-table block exceeds max_words, split by sentences
                if blk_wc > max_words and not blk.startswith("|"):
                    if current_blocks:
                        flush(current_blocks)
                        current_blocks, current_wc = [], 0
                    sents = re.split(r"(?<=[.!?])\s+", blk)
                    sub_sents: List[str] = []
                    sub_wc = 0
                    for s in sents:
                        swc = len(s.split())
                        if sub_wc + swc > max_words and sub_sents:
                            flush([" ".join(sub_sents)])
                            sub_sents = sub_sents[-overlap_sentences:] if overlap_sentences else []
                            sub_wc = sum(len(x.split()) for x in sub_sents)
                        sub_sents.append(s)
                        sub_wc += swc
                    if sub_sents:
                        flush([" ".join(sub_sents)])
                    continue

                if current_wc + blk_wc > max_words and current_blocks and current_wc >= min_words:
                    flush(current_blocks)
                    current_blocks = [blk]
                    current_wc = blk_wc
                else:
                    current_blocks.append(blk)
                    current_wc += blk_wc

            if current_blocks:
                flush(current_blocks)
    return chunks
