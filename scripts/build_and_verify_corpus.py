import csv
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.parser import load_and_parse_corpus
from src.chunker import chunk_fixed_overlap, chunk_section_aware


def main():
    docs = load_and_parse_corpus(PROJECT_DIR)
    fixed_chunks = chunk_fixed_overlap(docs)
    section_chunks = chunk_section_aware(docs)

    print(f"Parsed {len(docs)} documents, total pages = {sum(d.pages for d in docs)}")
    print(f"Fixed-size chunks:    {len(fixed_chunks)} (avg {sum(c.word_count for c in fixed_chunks)/len(fixed_chunks):.1f} words)")
    print(f"Section-aware chunks: {len(section_chunks)} (avg {sum(c.word_count for c in section_chunks)/len(section_chunks):.1f} words)")
    print("\nPer-document breakdown:")
    for d in docs:
        f_cnt = sum(1 for c in fixed_chunks if c.doc_id == d.doc_id)
        s_cnt = sum(1 for c in section_chunks if c.doc_id == d.doc_id)
        print(f"  {d.doc_id:18s} | {d.date} | {d.status:10s} | {d.pages:2d}p | {len(d.sections):3d} secs | F:{f_cnt:3d} S:{s_cnt:3d}")

    # Export corpus_metadata.csv for easy inspection
    meta_json = json.loads((PROJECT_DIR / "data" / "corpus_metadata.json").read_text(encoding="utf-8"))
    csv_path = PROJECT_DIR / "data" / "corpus_metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "doc_id", "title", "circular_no", "date", "category", "status",
                "superseded_by", "pages", "word_count", "source_type", "url", "parsing_complications"
            ],
        )
        writer.writeheader()
        for row in meta_json:
            writer.writerow({
                "doc_id": row["doc_id"],
                "title": row["title"],
                "circular_no": row["circular_no"],
                "date": row["date"],
                "category": row["category"],
                "status": row["status"],
                "superseded_by": row.get("superseded_by") or "",
                "pages": row["pages"],
                "word_count": row["word_count"],
                "source_type": row["source_type"],
                "url": row["url"],
                "parsing_complications": "; ".join(row.get("parsing_complications", [])),
            })

    # Inspect key diffs between superseded and active circulars so eval questions are 100% verbatim-grounded
    print("\n--- SUPERSESSION DIFF CHECK ---")
    for target in ["RBI_DL_2022", "RBI_DLG_2023", "RBI_DL_2025", "RBI_OFFLINE_2022", "RBI_OFFLINE_2024", "RBI_EMANDATE_2023", "RBI_COFT_2023"]:
        d = next(x for x in docs if x.doc_id == target)
        print(f"\n=== {d.doc_id} ({d.date}, {d.status}) ===")
        for sec in d.sections:
            low = (sec.heading + " " + sec.text).lower()
            if any(k in low for k in ["cooling-off", "cooling off", "look-up", "5%", "five per cent", "cims", "multiple lenders", "1,000", "5,000", "200", "500", "2,000", "1,00,000", "15,000", "token"]):
                snippet = sec.text[:350].replace("\n", " ")
                print(f"  [{sec.heading[:60]}]: {snippet}...")


if __name__ == "__main__":
    main()
