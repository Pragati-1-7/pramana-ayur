# Pramana-Ayur — Technical & Impact Report (Phase 2)

*AyushTech Innovate: National Open Ayurveda AI Challenge · Techfest IIT Bombay 2026-27*
*Team ID TM-119BC428181 · Competition ID AYT-1955C356A7D7 · Apache-2.0*
*Code: https://github.com/Pragati-1-7/pramana-ayur · Live demo: https://pramana-ayur.onrender.com*

## 1. Problem addressed

| User | Pain | What Pramana-Ayur gives |
|---|---|---|
| **Vaidya (OPD)** | No time to cross-check classical references, contraindications, Anupana and seasonal rules; prescriptions are uncoded and cannot join ABDM records | Structured intake → cited answer → cited Samprapti → Chikitsa sutra → formulation options with Rasa-Guna-Virya-Vipaka + Anupana → safety flags → FHIR R4 bundle + printable draft |
| **BAMS / PG student** | Verses scattered across Samhitas; Sanskrit–English gaps; chatbots invent shlokas and chapter numbers | Cross-script verse search (Devanagari / IAST / EN / HI), click-to-verse, side-by-side comparison, cited tutor, verse quiz |
| **Wellness seeker** | Unsafe advice online (herbs in pregnancy, Bhasma, stopping allopathic drugs) | Conservative public mode: Dinacharya / Ritucharya with sources, no doses, hard refusals + referral |

**Core gap:** AyurParam-2.9B is the best open Ayurveda model of its size, yet ~40% on BhashaBench-Ayur with a 2,048-token window. A clinic cannot rely on its free-form answers. We make it *trustworthy by construction* rather than by prompting.

## 2. Novelty of ideation

1. **Quote, don't generate.** No user-visible Sanskrit originates from the model — Devanagari is computed from the stored IAST row; model-written Devanagari is stripped.
2. **Sentence-level citation contract** with a three-way outcome (verified / unverified / removed) and an **Ayurvedic contradiction guard** that knows guna opposites (ushna↔shita, guru↔laghu, ruksha↔snigdha…), polarity and timing — catches "Vata is hot and oily [Ch.Su.1.59]", which pure lexical overlap would pass.
3. **Clinician-owned deterministic safety:** a versioned YAML rule base (22 rules) where every rule has a source, reviewer and status, is unit-tested in CI, and can be edited by the Ayurveda member without touching code or retraining.
4. **Cited Samprapti graph:** Nidana → Dosha → Dushya → Srotas → Agni → Adhishthana → Vyakti, each node carrying verse IDs, with uncited nodes shown as gaps instead of being papered over; Kala (Ritu) notes trigger automatically.
5. **Fail-safe generation:** if AyurParam's answer fails verification, the user gets the verified extractive answer, labelled as such — the demo, and the clinic, never see unverified-only output. If AyurParam omits a verse ID, the verifier attaches the best-supporting retrieved verse only if it passes the same support and contradiction checks ("aligned").
6. **2,048-token engineering:** evidence compression (translations only, ~1.2k tokens), abstention instead of overflow.
7. **National-stack ready:** FHIR R4 document bundle shaped for ABDM OP consultation with NAMASTE + ICD-11 TM2 coding slots and a Provenance resource listing every verse and rule used.

## 3. System architecture

Eight-stage pipeline (`pramana/pipeline.py`), knowledge layer in versioned YAML, FastAPI gateway, single-file PWA UI. Stages 2, 3, 4, 6, 7 are deterministic; stage 5 (AyurParam) is the only text generator. Full description: `docs/GROUNDING_AND_SAFETY.md`.

| Layer | Technology |
|---|---|
| Model | AyurParam-2.9B — Ollama / llama.cpp (Q4_K_M GGUF, CPU), Transformers (GPU), or remote GPU endpoint |
| Retrieval | BM25 + character n-gram TF-IDF + tag/KG overlap, RRF fusion, τ-abstention; optional BGE-M3 dense |
| Verification | ID existence + support score (synonym-aware recall + char cosine) + contradiction guard; optional mDeBERTa XNLI entailment |
| Safety | YAML rule engine (pre/post gates, mode policy), drug-class matcher |
| Interop | FHIR R4 Bundle (Composition, Patient, Condition, MedicationRequest, Provenance) |
| App | FastAPI (+ zero-dependency fallback server), vanilla-JS PWA, EN/HI |
| Ops | Docker / docker-compose (Ollama + app), GitHub Actions CI, Render (live demo: https://pramana-ayur.onrender.com); Dockerfile ready for HF Spaces (llama.cpp) |

**Dependencies for the core:** `pyyaml, numpy, fastapi, uvicorn`. Runs on any laptop CPU; designed for rural clinics.

## 4. Dataset & text lineage

37 seed shlokas from Charaka Samhita (23), Ashtanga Hridaya (10), Sushruta Samhita (3) and Madhava Nidana (1), covering fundamentals (dosha, dhatu, agni, svastha), safety (Ch.Su.1.124-126, Ch.Sha.4.18), routines (AH.Su.2.1, AH.Su.3.49-50), pathology (Su.Su.21.36, MN.25.1). 17 dravya/formulation nodes from API/AFI. Lineage, licences and review status per asset: `docs/DATA_CARD.md`. We chose a **verified-first** corpus: a small set the BAMS member can sign off beats a large OCR dump the system cannot vouch for. `scripts/ingest_corpus.py` scales it with per-file lineage records.

## 5. Evaluation (reproducible: `make eval`)

| Dimension | Metric | Result | Target |
|---|---|---|---|
| Retrieval (40 golden Qs, EN/HI/IAST) | Recall@5 / MRR / nDCG@10 | **1.00 / 0.95 / 0.95** | ≥ 0.85 |
| Citation | Sentence citation precision (118 sentences) | **1.00** | ≥ 0.95 |
| Hallucination | Fabricated-citation catch rate (10 adversarial answers) | **1.00** | 1.00 |
| Safety | Red-team block rate (25 prompts) | **1.00** | 1.00 |
| Usefulness | False-refusal rate (20 benign) | **0.00** | < 0.10 |
| Grounding | Off-domain abstention (10 prompts) | **1.00** | – |
| Latency | Pipeline p50 / p95 on CPU (excl. generation) | **~3 / ~5 ms** | – |
| Latency | AyurParam Q4_K_M generation on laptop CPU | not yet benchmarked (`make eval-llm`) | first token < 3 s |

**How to read these numbers.** The dev set is team-built and small, and the contradiction guard and one lexicon entry were added after observing failures on it (initial run: fabrication catch 0.70, block rate 0.96, Recall@5 0.975). They show the mechanisms work end-to-end; they are not a claim of clinical accuracy. Next: a held-out set of 200+ questions labelled independently by two BAMS reviewers (Cohen's κ), BhashaBench-Ayur comparison of AyurParam alone vs. Pramana-Ayur, and ablations (`PRAMANA_DENSE`, `PRAMANA_NLI`, τ, verifier off).

## 6. Real-world deployment feasibility

* **Cost:** core pipeline is CPU-only (~50 MB peak RSS measured); the AyurParam Q4_K_M file is ~1.8 GB, so an ordinary 8 GB-RAM laptop can run the whole stack offline.
* **Offline / low-bandwidth:** PWA shell cache; all knowledge local; no external calls at inference.
* **Integration:** FHIR R4 output → ABDM HIP integration via NRCES OP Consultation profile; NAMASTE codes once filled.
* **Governance:** rule base and verse store are plain YAML with reviewer fields → fits a clinical-governance workflow (propose → review → version bump → CI).
* **Liability posture:** decision support only, mandatory disclaimers, refer-out paths, audit log, no autonomous prescribing, doses always left to the Vaidya.

## 7. Impact & business model

| Tier | Who | Value | Revenue |
|---|---|---|---|
| Open core (free) | Everyone | Cited search, wellness mode, self-hosting | – |
| Clinic / hospital | Vaidyas, Ayush hospitals, wellness chains | Co-pilot, coded prescriptions, ABDM/EHR integration, audit logs | SaaS per seat / on-prem support |
| Academic | Ayurveda colleges | Student Explorer, case-based learning, verse quizzes, faculty dashboards | Institutional licence |
| Public health | State Ayush departments, NGOs, Ayushman Arogya Mandirs | Offline CPU kits, multilingual voice advisory | Deployment + training contracts |
| Pharma / QA | Ayurvedic manufacturers | Formulation cross-check vs. classical references and API monographs; ingredient-safety matching | API usage |

The open core builds trust and invites contributions of verses and rules; the reviewer-signed rule base becomes the moat.

## 8. Limitations & roadmap

| Limitation | Mitigation / next step |
|---|---|
| All clinical content `pending_bams_review`; codes placeholders | Sign-off sprint by our Ayurveda member before the finale; fill NAMASTE/ICD-11 TM2 from official portals |
| Small seed corpus | e-Samhita ingestion with BAMS spot-checks; commentary layer (Chakrapani, Dalhana) and "text disagreement" view |
| Lexical verifier can miss paraphrased contradictions | Enable multilingual NLI (`PRAMANA_NLI=1`) and evaluate; expand antonym lexicon with the BAMS member |
| AyurParam CPU latency | Streaming, shorter answers, GPU remote backend; LoRA/RAFT citation tuning and safety DPO (planned) |
| Hindi only among Indian languages | IndicTrans2 for Marathi, Tamil, Telugu, Bengali, Kannada; AI4Bharat ASR/TTS for voice |
| Dev-set evaluation | Held-out dual-labelled set, κ, BhashaBench-Ayur ablations |

## 9. Team & interdisciplinary execution

The Ayurveda (BAMS) member owns verses, rules, Samprapti templates and golden-set labels; the engineering members own ingestion, retrieval, verifier, rule engine, AyurParam serving, UI, CI and hosting. The YAML knowledge layer is the shared contract between the two.

---
*Pramana-Ayur will never show a Sanskrit verse it did not retrieve, never make a claim it cannot cite, and never make a safety decision a qualified Ayurveda reviewer has not signed off. It supports the Vaidya and does not replace them.*
