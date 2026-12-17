"""
Superseded Circular Demonstration (Requirement 7):
  Compares a Naive RAG pipeline (handle_supersession=False) vs. our Version-Aware
  RAG pipeline (handle_supersession=True) on regulatory questions whose rules
  changed between repealed circulars (Sep 2022 Digital Lending Guidelines, Jun 2023 DLG
  Guidelines) and the active RBI (Digital Lending) Directions, 2025.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.chunker import chunk_section_aware
from src.llm import LLMClient
from src.parser import load_and_parse_corpus
from src.pipeline import RegulatoryRAGPipeline
from src.retriever import HybridRetriever


SUPERSESSION_TEST_QUESTIONS = [
    {
        "id": "SUP_1",
        "question": "What is the minimum cooling-off period a Regulated Entity must provide to a borrower to exit a digital loan without penalty?",
        "rule_change": "2022 Circular required >=3 days for loans >=7 days tenor and >=1 day for <7 days; 2025 Directions simplified this to not less than 1 day.",
    },
    {
        "id": "SUP_2",
        "question": "Under current RBI digital lending rules, what is the maximum Default Loss Guarantee (DLG) cap and which circular governs it?",
        "rule_change": "Jun 2023 DLG Guidelines were repealed and consolidated into Chapter VI (Section 23) of the May 2025 Digital Lending Directions (5% cap retained under the new Direction).",
    },
    {
        "id": "SUP_3",
        "question": "What did the repealed 2022 RBI Guidelines on Digital Lending require for the cooling-off period?",
        "rule_change": "Explicit historical query: version-aware router detects 'repealed 2022' and allows retrieving RBI_DL_2022 while clearly marking it SUPERSEDED.",
    },
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="hf", choices=["hf", "gemini", "groq"])
    args = parser.parse_args()

    docs = load_and_parse_corpus(PROJECT_DIR)
    chunks = chunk_section_aware(docs)
    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
    retriever = HybridRetriever(chunks, shared_embedder=embedder)
    llm = LLMClient(backend=args.backend)

    naive_pipe = RegulatoryRAGPipeline(retriever, llm, mode="hybrid", handle_supersession=False)
    aware_pipe = RegulatoryRAGPipeline(retriever, llm, mode="hybrid", handle_supersession=True)

    outputs = []
    for item in SUPERSESSION_TEST_QUESTIONS:
        q = item["question"]
        r_naive = naive_pipe.answer(q)
        r_aware = aware_pipe.answer(q)
        entry = {
            "id": item["id"],
            "question": q,
            "rule_change": item["rule_change"],
            "naive_rag": {
                "top_docs": [x.chunk.doc_id for x in r_naive.retrieved],
                "cited_chunks": r_naive.cited_chunk_ids,
                "answer": r_naive.answer,
            },
            "version_aware_rag": {
                "top_docs": [x.chunk.doc_id for x in r_aware.retrieved],
                "cited_chunks": r_aware.cited_chunk_ids,
                "advisories": r_aware.supersession_advisories,
                "answer": r_aware.answer,
            },
        }
        outputs.append(entry)
        print(f"\n=== {item['id']}: {q} ===")
        print(f"  [NAIVE] top_docs={entry['naive_rag']['top_docs']}")
        print(f"  [NAIVE] answer:  {entry['naive_rag']['answer']}")
        print(f"  [AWARE] top_docs={entry['version_aware_rag']['top_docs']}")
        print(f"  [AWARE] advisories={entry['version_aware_rag']['advisories']}")
        print(f"  [AWARE] answer:  {entry['version_aware_rag']['answer']}")

    out_path = PROJECT_DIR / "results" / "supersession_demo.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print(f"\nSaved supersession demo to {out_path}")


if __name__ == "__main__":
    main()
