| Configuration | Hit@5 | MRR@5 | Answer Correctness | Citation Accuracy | Refusal & Adv. Acc | Latency (E2E / Net) | Cost/Query (Actual / Gemini Equiv) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-Size + Dense | 91.4% | 0.639 | 91.4% | 85.7% | 100.0% | 2.56s / 1.16s | $0.00072 / $0.00072 |
| Fixed-Size + Hybrid (BM25+Dense) | 94.3% | 0.737 | 94.3% | 91.4% | 100.0% | 4.48s / 2.92s | $0.00073 / $0.00073 |
| Section-Aware + Dense | 88.6% | 0.688 | 94.3% | 85.7% | 100.0% | 4.15s / 2.17s | $0.00061 / $0.00061 |
| Section-Aware + Hybrid (BM25+Dense) | 91.4% | 0.786 | 97.1% | 91.4% | 100.0% | 2.94s / 1.90s | $0.00062 / $0.00062 |
| Section-Aware + Hybrid + Reranker | 97.1% | 0.837 | 100.0% | 97.1% | 100.0% | 3.69s / 2.55s | $0.00060 / $0.00060 |
