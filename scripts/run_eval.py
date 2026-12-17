"""
Main Evaluation Runner (with per-config checkpointing):
  Runs the full 2x2 matrix + Cross-Encoder Reranker ablation across all 50 questions:
    0: Fixed-Size + Dense
    1: Fixed-Size + Hybrid (BM25+Dense)
    2: Section-Aware + Dense
    3: Section-Aware + Hybrid (BM25+Dense)
    4: Section-Aware + Hybrid + Reranker

Usage:
  python scripts/run_eval.py --backend hf       # Zero-key local HuggingFace flan-t5-base
  python scripts/run_eval.py --backend gemini   # Gemini 3.5 Flash-Lite (requires GEMINI_API_KEY)
  python scripts/run_eval.py --backend groq     # Groq Llama-3.3-70B (requires GROQ_API_KEY)
  python scripts/run_eval.py --rescore          # Re-score saved checkpoints offline
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from sentence_transformers import CrossEncoder, SentenceTransformer

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.chunker import chunk_fixed_overlap, chunk_section_aware
from src.evaluator import ADVERSARIAL_POISON_CHUNKS, evaluate_config, rescore_checkpoint
from src.llm import LLMClient
from src.parser import load_and_parse_corpus
from src.pipeline import RegulatoryRAGPipeline
from src.retriever import HybridRetriever


def format_markdown_table(rows):
    headers = [
        "Configuration",
        "Hit@5",
        "MRR@5",
        "Answer Correctness",
        "Citation Accuracy",
        "Refusal & Adv. Acc",
        "Latency (E2E / Net)",
        "Cost/Query (Actual / Gemini Equiv)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for r in rows:
        net_lat = r.get("avg_net_latency_sec", r["avg_latency_sec"])
        g_eq = r.get("gemini_equiv_cost_usd", r.get("gemini_flash_equiv_cost_usd", r["avg_cost_usd"]))
        lines.append(
            f"| {r['configuration']} "
            f"| {r['hit_rate_at_5']*100:.1f}% "
            f"| {r['mrr_at_5']:.3f} "
            f"| {r['answer_correctness']*100:.1f}% "
            f"| {r['citation_accuracy']*100:.1f}% "
            f"| {r['refusal_accuracy']*100:.1f}% "
            f"| {r['avg_latency_sec']:.2f}s / {net_lat:.2f}s "
            f"| ${r['avg_cost_usd']:.5f} / ${g_eq:.5f} |"
        )
    return "\n".join(lines)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main():
    parser = argparse.ArgumentParser(description="Run Dvara RAG Assignment Benchmark")
    parser.add_argument("--backend", default="hf", choices=["hf", "gemini", "groq"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--indices", default="0,1,2,3,4", help="Comma-separated config indices to run")
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoints")
    parser.add_argument("--rescore", action="store_true", help="Re-score saved checkpoints without re-running LLMs")
    parser.add_argument("--gen-top-k", type=int, default=5, help="Retrieved chunks passed to the LLM (shipped results: 5)")
    parser.add_argument("--max-chunk-chars", type=int, default=0, help="Per-chunk prompt cap, 0 = none (shipped results: 0)")
    parser.add_argument("--max-tokens", type=int, default=256, help="LLM output token limit (shipped results: 256)")
    args = parser.parse_args()

    target_indices = {int(x.strip()) for x in args.indices.split(",") if x.strip()}
    results_dir = PROJECT_DIR / "results"
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    eval_items = json.loads((PROJECT_DIR / "data" / "eval_set.json").read_text(encoding="utf-8"))
    print(f"   Loaded {len(eval_items)} evaluation questions.", flush=True)

    config_names = [
        "Fixed-Size + Dense",
        "Fixed-Size + Hybrid (BM25+Dense)",
        "Section-Aware + Dense",
        "Section-Aware + Hybrid (BM25+Dense)",
        "Section-Aware + Hybrid + Reranker",
    ]

    print("1. Loading and parsing 14 RBI regulatory documents...", flush=True)
    docs = load_and_parse_corpus(PROJECT_DIR)
    fixed_chunks = chunk_fixed_overlap(docs) + ADVERSARIAL_POISON_CHUNKS
    section_chunks = chunk_section_aware(docs) + ADVERSARIAL_POISON_CHUNKS
    chunks_by_id = {c.chunk_id: c for c in fixed_chunks + section_chunks}

    if args.rescore:
        for idx, name in enumerate(config_names):
            if idx not in target_indices:
                continue
            ckpt_file = ckpt_dir / f"{idx}_{_slug(name)}.json"
            if not ckpt_file.exists():
                print(f"\n>>> Missing checkpoint [{idx}]: {ckpt_file}", flush=True)
                continue
            data = json.loads(ckpt_file.read_text(encoding="utf-8"))
            summary, recs = rescore_checkpoint(data, eval_items, chunk_lookup=chunks_by_id)
            ckpt_file.write_text(json.dumps({"summary": summary, "records": recs}, indent=2), encoding="utf-8")
            print(
                f"\n>>> Re-scored [{idx}] {name}: Hit@5={summary['hit_rate_at_5']*100:.1f}% | "
                f"MRR={summary['mrr_at_5']:.3f} | AnsAcc={summary['answer_correctness']*100:.1f}% | "
                f"CiteAcc={summary['citation_accuracy']*100:.1f}% | RefusalAcc={summary['refusal_accuracy']*100:.1f}%",
                flush=True,
            )
    else:
        print("2. Loading shared HuggingFace embedding & reranker models...", flush=True)
        embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        fixed_retriever = HybridRetriever(fixed_chunks, shared_embedder=embedder, shared_reranker=reranker)
        section_retriever = HybridRetriever(section_chunks, shared_embedder=embedder, shared_reranker=reranker)

        print(f"3. Initializing LLM backend: {args.backend} ...", flush=True)
        llm = LLMClient(backend=args.backend, model=args.model, max_tokens=args.max_tokens)

        configs = [
            (config_names[0], fixed_retriever, "dense", False),
            (config_names[1], fixed_retriever, "hybrid", False),
            (config_names[2], section_retriever, "dense", False),
            (config_names[3], section_retriever, "hybrid", False),
            (config_names[4], section_retriever, "hybrid", True),
        ]

        for idx, (name, ret, mode, use_rr) in enumerate(configs):
            if idx not in target_indices:
                continue
            ckpt_file = ckpt_dir / f"{idx}_{_slug(name)}.json"
            if ckpt_file.exists() and not args.force:
                print(f"\n>>> Skipping cached config [{idx}]: {name}", flush=True)
                continue
            print(f"\n>>> Running config [{idx}]: {name} ...", flush=True)
            pipe = RegulatoryRAGPipeline(
                retriever=ret,
                llm=llm,
                mode=mode,
                use_reranker=use_rr,
                handle_supersession=True,
                top_k=5,
                gen_top_k=args.gen_top_k,
                max_chunk_chars=args.max_chunk_chars,
            )
            summary, recs = evaluate_config(name, pipe, eval_items)
            ckpt_file.write_text(json.dumps({"summary": summary, "records": recs}, indent=2), encoding="utf-8")
            print(
                f"    Hit@5={summary['hit_rate_at_5']*100:.1f}% | MRR={summary['mrr_at_5']:.3f} | "
                f"AnsAcc={summary['answer_correctness']*100:.1f}% | CiteAcc={summary['citation_accuracy']*100:.1f}% | "
                f"RefusalAcc={summary['refusal_accuracy']*100:.1f}% | Lat={summary['avg_latency_sec']:.2f}s",
                flush=True,
            )

    # Merge all available checkpoints into final results artifacts
    summaries = []
    all_records = {}
    failed_records = {}
    for idx, name in enumerate(config_names):
        ckpt_file = ckpt_dir / f"{idx}_{_slug(name)}.json"
        if ckpt_file.exists():
            data = json.loads(ckpt_file.read_text(encoding="utf-8"))
            summaries.append(data["summary"])
            all_records[name] = data["records"]
            failed_records[name] = [r for r in data["records"] if not r.get("correct", True)]

    if summaries:
        csv_path = results_dir / "results_table.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)

        md_table = format_markdown_table(summaries)
        (results_dir / "results_table.md").write_text(md_table + "\n", encoding="utf-8")
        (results_dir / "detailed_predictions.json").write_text(
            json.dumps(all_records, indent=2), encoding="utf-8"
        )
        (results_dir / "failed_questions.json").write_text(
            json.dumps(failed_records, indent=2), encoding="utf-8"
        )
        print("\n================ RESULTS TABLE ================", flush=True)
        print(md_table, flush=True)


if __name__ == "__main__":
    main()
