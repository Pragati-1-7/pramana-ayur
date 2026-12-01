---
title: Pramana-Ayur
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
license: apache-2.0
short_description: Source-grounded, safety-first Ayurveda co-pilot on AyurParam
---

# Pramana-Ayur · प्रमाण

**A source-grounded, safety-first clinical co-pilot for Vaidyas, built on [AyurParam](https://huggingface.co/bharatgenai/AyurParam).**
Every claim is backed by a classical verse. Every safety decision is backed by a reviewed rule.

> Techfest 2026-27 · AyushTech Innovate: National Open Ayurveda AI Challenge · Team **TM-119BC428181** · Competition ID **AYT-1955C356A7D7**
> **Live demo:** https://pramana-ayur.onrender.com (free tier, first load may take ~50 s; runs the full verified pipeline in extractive mode — AyurParam generation runs locally via Ollama, see Quick start)
> Track: Clinical & Practitioner Intelligence (with Academic Retrieval and Public Wellness modes) · License: Apache-2.0

AyurParam-2.9B is the strongest open Ayurveda model in its size class, but it scores ~40% on BhashaBench-Ayur and has a 2,048-token window. Used alone, it cannot be trusted in a clinic. Pramana-Ayur wraps it so that **the model writes explanations but never decides what is true or what is safe.**

| Commitment | How it is enforced in code |
|---|---|
| Never show a Sanskrit verse it did not retrieve | Devanagari is *derived* from the stored IAST row (`pramana/translit.py`); model-written Devanagari is stripped (`verifier.py`, layer L3) |
| Never make a claim it cannot cite | Sentence-level citation contract: ID must exist + support score + contradiction guard, else *removed* / *unverified* (`verifier.py`, L4) |
| Never make a safety decision a reviewer has not signed | Deterministic YAML rule engine with source + reviewer + status per rule (`data/rules/safety_rules.yaml`, `safety.py`, L1/L5/L6) |
| Never answer from model memory | Retrieval abstention gate τ + off-domain coverage check (`retriever.py`, L2) |

---

## Quick start (Windows / macOS / Linux, CPU only)

```bash
git clone https://github.com/Pragati-1-7/pramana-ayur && cd pramana-ayur
pip install -r requirements.txt               # pyyaml, numpy, fastapi, uvicorn - that's it
ollama pull hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M   # AyurParam 2.9B, Q4_K_M GGUF (~1.8 GB)
python -m pramana --port 8000                 # open http://localhost:8000   (API docs: /docs)
```
Windows: double-click **`run.bat`**. Docker: **`docker compose up`** (starts Ollama + AyurParam + app).

No GPU, no Ollama? It still runs: the generator falls back to a deterministic **extractive** mode (verified verse translations only) and the UI says so. Choose a backend with `PRAMANA_LLM=ollama|llamacpp|transformers|remote|extractive|auto`.

| Command | What it does |
|---|---|
| `make test` | 20 unit tests: every safety rule, red-team suite, verifier, retriever |
| `make eval` | Reproduces all metrics → `eval/results.md` |
| `make eval-llm` | Same, with AyurParam in the loop |

## What you can do with it

**🩺 Vaidya Co-pilot** – structured intake (age, Prakriti, Ritu, pregnancy, current allopathic medicines) → cited answer → **cited Samprapti chain** (Nidana → Dosha → Dushya → Srotas → Agni → Adhishthana → Vyakti) → Chikitsa sutra → classical formulation options with Rasa/Guna/Virya/Vipaka and Anupana → **safety flags** (pregnancy, Rasaushadhi, drug–herb, PPI duplication, Ritu) → **FHIR R4 bundle** (ABDM-shaped, NAMASTE / ICD-11 TM2 slots) → printable draft → adverse-event link.

**📜 Student Explorer** – cross-script verse search (Devanagari, IAST, English, Hindi; sandhi-tolerant char-n-gram index), click-to-verse drawer, side-by-side verse comparison, cited tutor, verse quiz.

**🌿 Public Wellness** – Dinacharya / Ritucharya for the current season, conservative answers, never doses or metal preparations, hard refusals + referral for red flags.

**🛡️ Trust & Safety** – live architecture, measured metrics, full rule base, dravya knowledge graph, data lineage.

Every view works in **English and Hindi**.

## Architecture

```
                       Next-gen UI (single-file PWA, EN / HI)  ·  FastAPI gateway
 ┌───────────┬──────────────┬────────────────┬──────────────┬──────────────┬──────────────┬──────────────┬───────────┐
 │1 Intake   │2 Safety      │3 Hybrid        │4 Samprapti   │5 AyurParam   │6 Citation    │7 Safety      │8 Formatter│
 │symptoms,  │  PRE-gate    │  retriever     │  reasoner    │  2.9B (Q4)   │  verifier    │  POST-gate   │3 levels + │
 │Prakriti,  │red flags,    │BM25 + char-    │cited template│ <context>    │ID exists +   │contra-ind.,  │confidence │
 │Ritu, meds │vulnerable,   │ngram + tag/KG  │over KG       │ <user>       │support +     │Anupana, Ritu,│badge,FHIR │
 │           │dose requests │RRF, τ-abstain  │              │ <assistant>  │contradiction │drug–herb     │           │
 └───────────┴──────────────┴────────────────┴──────────────┴──────────────┴──────────────┴──────────────┴───────────┘
   deterministic: 2,3,4,6,7          only text generator: 5          ✔ cited · ⚠ cited warning · ⛔ refuse + referral · ∅ abstain
 Knowledge layer (versioned YAML, reviewer-editable): verses.yaml · lexicon.yaml · dravya.yaml (KG) · samprapti.yaml · rules/safety_rules.yaml
```

How AyurParam is used: (1) **grounded generator** in its native context-QA format with a per-sentence verse-ID contract; (2) **fallback-safe**: if its output fails verification it is replaced by the verified extractive answer, never shown unverified-only; (3) planned offline **doc2query** and RAFT-style LoRA (see report). Context is packed to ~1.2k tokens (evidence compression, no Sanskrit in the prompt) so it fits the 2,048 window.

Details: [`docs/GROUNDING_AND_SAFETY.md`](docs/GROUNDING_AND_SAFETY.md) · Report: [`docs/TECHNICAL_IMPACT_REPORT.md`](docs/TECHNICAL_IMPACT_REPORT.md) · Data card: [`docs/DATA_CARD.md`](docs/DATA_CARD.md)

## Results (`make eval`, dev set v0.2)

See [`eval/results.md`](eval/results.md). Headline: Recall@5 1.00 · MRR 0.95 · citation precision 1.00 · fabricated-citation catch 10/10 · red-team block 25/25 · false refusals 0/20 · off-domain abstention 10/10 · pipeline p50 < 5 ms on CPU (excluding generation).
**Honest caveat:** this is a small team-built dev set over a 37-verse seed corpus; some guards were tuned on it. A held-out, dual-BAMS-labelled set (κ reported) is the next milestone.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/ask` | `{query, mode: vaidya\|student\|public, lang: en\|hi, patient:{age,pregnancy,meds,…}}` → full cited, safety-checked result |
| GET | `/api/search?q=` | Verse search with score breakdown |
| GET | `/api/verse/{id}` | Verse in Devanagari / IAST / EN / HI with review status |
| POST | `/api/fhir` | FHIR R4 document bundle for a result |
| GET | `/api/rules` · `/api/graph` · `/api/metrics` · `/api/lineage` | Transparency endpoints |
| POST | `/api/generate` | Expose AyurParam from a GPU box to a CPU-hosted UI (`PRAMANA_LLM=remote`) |

## Repository map

```
pramana/        translit · store · retriever · safety · verifier · clinical · llm · pipeline · fhir · api_core · server
data/           verses.yaml · lexicon.yaml · dravya.yaml · samprapti.yaml · rules/safety_rules.yaml
eval/           golden.yaml (retrieval, red-team, benign, off-domain, fabrication) · run_eval.py · results.md
tests/          rule, verifier and retriever tests (run in CI)
web/            index.html (UI) · PWA manifest + service worker
scripts/        ingest_corpus.py (bulk verse ingestion with lineage)
docs/           grounding & safety architecture · technical & impact report · data card
```

## Clinical status & disclaimer

All seed verses, rules and Samprapti templates are marked `pending_bams_review` until the team's Ayurveda member signs them off against the stated edition; NAMASTE / ICD-11 TM2 codes are placeholders (`TBD-verify`) and are visibly flagged. **Pramana-Ayur is decision support. It does not prescribe. Final judgement rests with the Vaidya.**

## Credits

AyurParam © BharatGen (Apache-2.0) · GGUF conversion: A-Aryam/AyurParam-GGUF · Classical texts: Charaka Samhita, Sushruta Samhita, Ashtanga Hridaya, Madhava Nidana (public domain). See `NOTICE`.
