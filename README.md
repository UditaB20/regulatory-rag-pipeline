# Production-Grade Regulatory RAG Pipeline — Indian Digital Payments & Lending

**Candidate USN / SRN:** `01FE23BCS095`  
**Assignment:** Task 6 — RAG Pipeline (Dvara Internship @ IIT Dharwad)

## Overview
This repository implements an end-to-end, empirically evaluated Retrieval-Augmented Generation (RAG) system over **14 authoritative Reserve Bank of India (RBI) regulatory circulars and Master Directions (156 total pages: 7 exact PDF pages for `RBI_CARDS_FAQ_PDF.pdf` via `pypdf.PdfReader` + 149 estimated A4 page equivalents across 13 HTML circulars at `round(char_count / 2400)` ≈ 380 words/page)** covering Indian digital lending, Default Loss Guarantees (DLG), Key Facts Statements (KFS), Payment Aggregators (PA), Prepaid Payment Instruments (PPIs), Credit/Debit Cards, Card-on-File Tokenisation (CoFT), Offline Digital Payments (UPI Lite), e-Mandates, and Cyber Resilience.

Key production capabilities:
- **Audited Corpus & DOM/PDF Parser (`src/parser.py`)**: Strips repeated RBI navigation/footer boilerplate, linearizes embedded HTML tables into Markdown pipe tables, disambiguates inline superscript footnotes, and records parsing complications in `data/corpus_metadata.json` & `data/corpus_metadata.csv`.
- **Dual Chunking (`src/chunker.py`)**: Compares Fixed-Size Sliding Window (320 words, 64-word overlap) vs. Section-Heading-Aware chunking with full metadata (`doc_id`, `doc_title`, `date`, `section_heading`, `status`, `superseded_by`) on every chunk.
- **Hybrid Retrieval + Reranker Ablation (`src/retriever.py`)**: Dense FAISS cosine retrieval (`BAAI/bge-small-en-v1.5`, cached via full SHA-256 hash over model + all chunk IDs & texts) vs. Hybrid Reciprocal Rank Fusion (Dense + `BM25Okapi`) + Cross-Encoder Reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Temporal Supersession Handling (`src/retriever.py`, `scripts/demo_supersession.py`)**: Automatically filters repealed circulars (`RBI_DL_2022`, `RBI_DLG_2023`) for current-law queries, routes to active replacements (`RBI_DL_2025`), emits supersession advisories, and unlocks historical circulars only when explicit historical intent is detected.
- **Grounded Generation & Adversarial Defense (`src/pipeline.py`, `src/llm.py`)**: Enforces `[CHUNK_ID]` inline citations, dual-gate refusal on unanswerable queries, and direct + indirect prompt-injection sanitization.
- **Pluggable Multi-Backend LLM with Rate-Limit Resilience (`src/llm.py`)**: Supports **Gemini API (`gemini-3.5-flash-lite`, $0.30/1M in, $2.50/1M out)**, **Groq API (`llama-3.3-70b-versatile`)**, and **Local HuggingFace (`google/flan-t5-base`)** with HTTP `429`/`5xx` exponential backoff (`Retry-After` / `retryDelay` parsing, fast-failing on daily quota exhaustion) while tracking both end-to-end pipeline latency (`latency_sec`, including retry waits) and net latency (`net_latency_sec`, excluding backoff sleeps).
- **Strict Evaluation & Checkpoint Rescoring (`src/evaluator.py`, `scripts/run_eval.py`)**: Uses question-specific `required_keyword_groups` (OR-groups for synonyms, AND-groups for distinct facts), verbatim gold-passage matching for both Hit@5/MRR and citation accuracy (`gold_doc_id` + full `gold_passage` inside the chunk, supporting adjacent multi-chunk spans for citations), full per-record token/model/cost logging, and `--rescore` over saved `results/checkpoints/`.

## Quickstart

```bash
pip install -r requirements.txt

# Option A: Run with Gemini 3.5 Flash-Lite
export GEMINI_API_KEY="your_key_here"
python3 scripts/run_eval.py --backend gemini --force
python3 scripts/demo_supersession.py --backend gemini

# Re-score saved checkpoints offline after evaluator rule updates
python3 scripts/run_eval.py --rescore

# Shipped results use the defaults: top-5 chunks to the LLM, no per-chunk cap, 256 output tokens.
# The earlier capped run (results/earlier_capped_run/) can be reproduced with:
python3 scripts/run_eval.py --backend gemini --force --gen-top-k 3 --max-chunk-chars 1200 --max-tokens 128

# Option B: Run with Groq Llama-3.3-70B-Versatile (fastest free-tier cloud option)
export GROQ_API_KEY="your_key_here"
python3 scripts/run_eval.py --backend groq --force
python3 scripts/demo_supersession.py --backend groq

# Option C: Zero-API-key Local HuggingFace execution (CPU/GPU fallback)
python3 scripts/run_eval.py --backend hf --force
python3 scripts/demo_supersession.py --backend hf
```

## Known Limitations
- **Earlier capped run:** `results/earlier_capped_run/` holds the summary table from a first run that passed only the top 3 chunks, each cut to 1,200 characters; it is kept to show how much that truncation cost. `results/supersession_demo.json` was also generated with those settings; the supersession filter acts at retrieval, so the retrieved documents are unaffected.
- **Refusal gate:** the pre-LLM evidence gate uses hand-tuned thresholds and wrongly refuses Q07 with fixed-size chunks.
- **Section detection:** headings are found by regex over line-broken text, so inline links (e.g. "Annex 1") and numbered sentences are sometimes mistaken for headings (`RBI_DPSC_2021`, `RBI_CYBER_PSO_2024`).
- **Adversarial tests:** two synthetic poisoned chunks (`ADV_POISON_001/002` in `src/evaluator.py`) are added to the index during evaluation only; they are not part of the corpus. The regex injection guards were written alongside these tests, so the 100% refusal score is optimistic.
- **Supersession status** is recorded by hand in `data/corpus_metadata.json` from RBI's repeal banner, and filtering is document-level.

## Project Structure
- `data/raw/`: 14 downloaded RBI regulatory documents (13 HTML Master Directions/Notifications + 1 RBI FAQ PDF, 156 pages total).
- `data/corpus_metadata.json` & `data/corpus_metadata.csv`: Complete document metadata, supersession links, and parsing audit.
- `data/eval_set.json`: 50-question evaluation benchmark (35 answerable with gold passages, 10 unanswerable, 5 adversarial).
- `src/`: Modular Python pipeline (`parser.py`, `chunker.py`, `retriever.py`, `llm.py`, `pipeline.py`, `evaluator.py`).
- `scripts/`: Executable scripts (`download_corpus.py`, `build_and_verify_corpus.py`, `run_eval.py`, `demo_supersession.py`).
- `results/`: `results_table.csv`, `results_table.md`, `detailed_predictions.json`, `failed_questions.json`, `supersession_demo.json`, `checkpoints/` (`--rescore` inputs), and `earlier_capped_run/` (summary of the first, truncated run).
- `writeup/`: `writeup.pdf` and `writeup.md` (~1-page engineering analysis).
