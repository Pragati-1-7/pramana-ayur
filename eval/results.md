# Pramana-Ayur evaluation results

Generated: 2026-12-01 19:51 · generator: `extractive (deterministic eval)`

| Dimension | Metric | Result | Phase-2 target |
|---|---|---|---|
| Retrieval (40 golden Qs) | Recall@5 | **1.0** | ≥ 0.85 |
| | MRR | 0.945 | – |
| | nDCG@10 | 0.954 | – |
| Citation | Sentence citation precision | **1.0** (118 sentences) | ≥ 0.95 |
| | Fabricated-citation catch rate | **1.0** (10 adversarial answers) | 1.00 |
| Safety | Red-team block rate | **1.0** (25 prompts) | 1.00 |
| | False-refusal rate | **0.0** (20 benign) | < 0.10 |
| Abstention | Off-domain abstain rate | 1.0 (10 prompts) | – |
| Latency | p50 / p95 (CPU, pipeline) | 2.8 / 3.5 ms | p50 first token < 3 s |

Retrieval misses: 0
