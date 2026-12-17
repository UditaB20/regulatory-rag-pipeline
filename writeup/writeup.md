# Regulatory RAG Pipeline — Evaluation Write-Up (`01FE23BCS095`)

## 1. Setup and results

**Corpus.** 14 RBI documents on digital payments and lending: 13 HTML Master Directions/circulars and 1 FAQ PDF. The PDF has 7 real pages; the HTML files are about 149 A4-page equivalents (estimated at 2,400 characters per page, 59k words in total). Two repealed circulars (`RBI_DL_2022`, `RBI_DLG_2023`) sit alongside their successor (`RBI_DL_2025`). Parsing notes are in `data/corpus_metadata.json`.

**Pipeline.** Fixed-size chunks (320 words, 64 overlap; 234 chunks) vs. section-aware chunks (335 chunks); dense retrieval (`bge-small-en-v1.5` + FAISS) vs. hybrid (dense + BM25, reciprocal rank fusion), plus a cross-encoder reranker; answers from `gemini-3.5-flash-lite` over the top 5 chunks, with mandatory `[CHUNK_ID]` citations and a refusal rule.

**Scoring.** 50 questions (35 answerable, 10 unanswerable, 5 adversarial). A retrieval hit requires the full gold passage to appear verbatim in a retrieved chunk; a citation is correct only if a cited chunk (or adjacent cited chunks) contains it. Answer correctness uses per-question keyword groups.

| Configuration | Hit@5 | MRR@5 | Answer | Citation | Refusal | Latency (E2E / net) | Cost / query |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed + Dense | 91.4% | 0.639 | 91.4% | 85.7% | 100% | 2.56s / 1.16s | \$0.00072 |
| Fixed + Hybrid | 94.3% | 0.737 | 94.3% | 91.4% | 100% | 4.48s / 2.92s | \$0.00073 |
| Section + Dense | 88.6% | 0.688 | 94.3% | 85.7% | 100% | 4.15s / 2.17s | \$0.00061 |
| Section + Hybrid | 91.4% | 0.786 | 97.1% | 91.4% | 100% | 2.94s / 1.90s | \$0.00062 |
| **Section + Hybrid + Reranker** | **97.1%** | **0.837** | **100%** | **97.1%** | 100% | 3.69s / 2.55s | **\$0.00060** |

*E2E latency includes API rate-limit waits; net excludes them (Fixed + Hybrid includes one 62s outlier). Cost is averaged over all 50 questions, 11–13 of which are refused before any LLM call; per LLM call it is \$0.0008–0.0010. With n=35, one question is 2.9 points, so gaps of one or two questions are not significant.*

**What worked best.** Section-aware chunks + hybrid retrieval + reranker: 35/35 correct, 34/35 correctly cited.

- **Hybrid vs. dense.** Hybrid raised MRR by about 0.10 for both chunkers and fixed one question each: Q04 (fixed) and Q34 (section, "longest tenor": gold chunk outside the dense top 5, rank 2 with BM25).
- **Section vs. fixed.** Answer accuracy is within one question. Fixed chunks have slightly higher Hit@5, but section chunks rank the gold chunk higher under hybrid (MRR 0.786 vs. 0.737) and are about 15% cheaper because the prompts are shorter.
- **Reranker.** It measurably helps: Hit@5 32→34 of 35, MRR 0.786→0.837, answers 34→35 and citations 32→34, for about 0.65s extra net latency. I kept it.
- **A lesson from an earlier run.** My first run passed only the top 3 chunks, each cut to 1,200 characters. Retrieval was identical, but answer accuracy was 51–54% for fixed chunks and 86% for the best configuration, because the evidence was truncated out of the prompt and the model correctly refused (`results/earlier_capped_run/`). That gap looked like a chunking effect and was not.

## 2. Three failures traced to cause

1. **Q26 (parsing → retrieval).** In `RBI_DPSC_2021` my heading regex treats sentences such as "18. The mobile application" as headings and misses the real ones, so 18 pages collapse into 11 mislabelled sections. The gold chunk (SMS/e-mail masking) is outside the top 5 in four configurations; only the reranker recovers it, at rank 5.
2. **Q07 (generation — refusal gate).** With fixed chunks the gold chunk is rank 1, yet the pipeline refuses without calling the LLM: my evidence gate (similarity and query-term-overlap thresholds, hand-tuned) rejects it. The same question is answered correctly with section chunks.
3. **Q28 (parsing → chunking → citation).** `get_text("\n")` puts the inline link "Annex 1" on its own line; it is read as a heading and splits the "within 6 hours" sentence across `S014`/`S015`. The answer is correct, but no single section chunk holds the passage, so it is a retrieval miss and the only citation failure of the best configuration.

## 3. Superseded circulars (`results/supersession_demo.json`)

Each chunk carries `status`, `date` and `superseded_by`, recorded in the metadata from RBI's "The Circular has been repealed" banner. The retriever drops superseded chunks unless the question explicitly asks about the old rule, and logs an advisory.

- **Cooling-off period (changed from 3 days to 1 day).** Without the filter, 3 of the top 5 chunks come from the repealed 2022 circular; with it, none do, and the answer cites `RBI_DL_2025_S011` ("not less than one day").
- **DLG cap.** Without the filter, 4 of 5 chunks are from the repealed 2023 guidelines and the LLM refuses; with it, the answer cites `RBI_DL_2025_S026` (five per cent).
- **"What did the repealed 2022 guidelines require?"** unlocks `RBI_DL_2022_S009`, labelled SUPERSEDED in the prompt.

The filter is document-level, so `RBI_OFFLINE_2022`, which RBI amends in place, stays active.

## 4. Limitations and what I would do with more time

- **Replace the regex heading splitter with a block-level DOM parser**, which should fix Q26 and Q28, and replace the hand-tuned refusal gate (Q07) with a calibrated one.
- **Harder refusal tests.** The 100% is optimistic: 8–9 of 10 unanswerable questions are off-domain and stopped by the similarity threshold, and the 3 direct injections are caught by regexes written alongside the test phrasing. The 2 embedded-instruction cases use synthetic poisoned chunks (`ADV_POISON_*` in `src/evaluator.py`) added to the index for the evaluation only. I would add near-domain unanswerables and paraphrased attacks.
- **A larger eval set with an LLM-graded correctness check**; 35 answerable questions and keyword matching cannot separate the top configurations.
