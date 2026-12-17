| Configuration | Hit@5 | MRR@5 | Answer Correctness | Citation Accuracy | Refusal & Adv. Acc | Latency (E2E / Net) | Cost/Query (Actual / Gemini Equiv) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-Size + Dense | 91.4% | 0.639 | 54.3% | 45.7% | 100.0% | 7.59s / 2.73s | $0.00038 / $0.00038 |
| Fixed-Size + Hybrid (BM25+Dense) | 94.3% | 0.737 | 51.4% | 45.7% | 100.0% | 5.82s / 2.72s | $0.00038 / $0.00038 |
| Section-Aware + Dense | 88.6% | 0.688 | 74.3% | 68.6% | 100.0% | 3.50s / 3.42s | $0.00037 / $0.00037 |
| Section-Aware + Hybrid (BM25+Dense) | 91.4% | 0.786 | 85.7% | 80.0% | 100.0% | 3.28s / 3.20s | $0.00039 / $0.00039 |
| Section-Aware + Hybrid + Reranker | 97.1% | 0.837 | 85.7% | 82.9% | 100.0% | 5.24s / 5.16s | $0.00037 / $0.00037 |
