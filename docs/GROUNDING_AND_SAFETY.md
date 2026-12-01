# Grounding & Safety Architecture — Pramana-Ayur v0.2

*Deliverable 3 · Team TM-119BC428181 · AyushTech Innovate, Techfest IIT Bombay 2026*

## 1. Design principle

AyurParam-2.9B is the **only free-text generator** in the system. Truth is decided by retrieval + a citation verifier; safety is decided by a deterministic, clinician-owned rule base. Both are inspectable, versioned and unit-tested. If any stage fails, the system degrades to a *less informative but still verified* answer — never to an unverified one.

```
query ─► 1 Intake ─► 2 PRE-gate ─┬─► ⛔ EMERGENCY / BLOCK → referral (no generation)
                                 └─► 3 Retriever ─┬─► ∅ abstain (score < τ or off-domain)
                                                  └─► 4 Samprapti (KG) ─► 5 AyurParam ─► 6 Verifier ─► 7 POST-gate ─► 8 Formatter
                                                                                         │ 0 verified sentences
                                                                                         └─► verified extractive answer
```

## 2. Source-grounding mechanism

### 2.1 Verse store (`data/verses.yaml`, `pramana/store.py`)
* One row per shloka with ID scheme `Text.Sthana.Adhyaya.Shloka` (e.g. `Ch.Su.1.60` = Charaka · Sutrasthana · Adhyaya 1 · Shloka 60).
* **IAST is canonical.** Devanagari is generated from IAST by a deterministic transliterator (`translit.py`) — so the UI can only ever show Sanskrit that exists as a stored row ("quote, don't generate"). Round-trip IAST→Devanagari→IAST is unit-tested.
* Each row: English + Hindi rendering (team paraphrase), topic tags, `review_status`, `edition_note` (e.g. Su.Su.15.41 vs 15.48 across editions), optional commentary layer.
* Bulk ingestion (`scripts/ingest_corpus.py`) validates IDs, normalises Unicode, converts Devanagari→IAST, de-duplicates, and appends a lineage record (file hash, licence, edition, counts).

### 2.2 Vocabulary bridge (gap G4) — `data/lexicon.yaml`
Colloquial English/Hindi → canonical Ayurvedic tags: "acidity / heartburn / खट्टी डकार / एसिडिटी" → `amlapitta`; "properties" → `guna`; etc. Also a Lakshana→Dosha map used only as a *hypothesis* in intake.

### 2.3 Hybrid retrieval (`pramana/retriever.py`)
| Signal | Why |
|---|---|
| BM25 over translation + ASCII-folded IAST + tags | precise term matching |
| Character 3–5-gram TF-IDF | robust to sandhi, IAST diacritics, spelling variants, Devanagari↔IAST |
| Tag / knowledge-graph overlap (query tags ∩ verse tags, plus disease tags from intake) | concept-level match ("heartburn" → amlapitta verses) |
| Optional dense BGE-M3 (`PRAMANA_DENSE=1`) | multilingual semantics |

Fused with **Reciprocal Rank Fusion**; an evidence-strength score combines rank agreement with absolute lexical/tag support.

**Abstention (L2):** answer is withheld if (a) top strength < τ (default 0.30, calibrated on the golden set) or (b) the query is off-domain — no domain tag, < 60% of content words in corpus vocabulary, and weak character match. Result: "Not found in the classical sources indexed" — the model is never asked to answer from memory.

### 2.4 Knowledge graph (`data/dravya.yaml`, `data/samprapti.yaml`, `/api/graph`)
Dravya → Rasa / Guna / Virya / Vipaka / Dosha-karma / Contraindication / Interaction, and Formulation → Roga. **Every edge carries a source** (API monograph, AFI, or verse ID). Samprapti templates are a fixed 7-step chain; each node lists supporting verse IDs and is rendered "unverified (needs reviewer citation)" when it has none — we do not hide gaps.

### 2.5 Generation contract (`pramana/llm.py`)
* Prompt in AyurParam's native context-QA format: `<context> [ID] translation … instruction <user> question <assistant>`.
* **Evidence compression:** translations only, no Sanskrit, packed to ~3,600 chars (~1.2k tokens) with half-verse truncation, leaving room for 160–220 new tokens inside the 2,048-token window.
* Instruction: 3–5 sentences, each ending with a bracketed verse ID; reply `NOT_IN_SOURCES` if unanswerable. Greedy decoding / temperature 0.2.
* Backends: Ollama (Q4_K_M GGUF, CPU), in-process llama.cpp (hosted demo), Transformers (GPU), remote GPU endpoint, or extractive.

## 3. Hallucination elimination — the seven layers

| Layer | Mechanism | Prevents | Code |
|---|---|---|---|
| **L1 Pre-gate** | Red flags (cardiac, GI bleed, stroke, infant fever, self-harm) → EMERGENCY; dose requests in pregnancy/children (public), Rasaushadhi self-use, stopping allopathic medicine, cure claims (D&MR Act 1954) → BLOCK | answering when it should refer | `safety.py::pre_gate` |
| **L2 Retrieval abstention** | τ threshold + off-domain coverage | answering from model memory | `retriever.py` |
| **L3 Quote-don't-generate** | Devanagari only from verse rows; model-written Devanagari stripped (Hindi mode strips shloka-like spans) | fake shlokas | `translit.py`, `verifier.py` |
| **L4 Citation verifier** | per sentence: (a) cited ID exists, else **removed**; (b) support score ≥ 0.35 (content-word recall with synonym map + char-n-gram cosine, optional multilingual NLI); (c) **contradiction guard** — guna antonyms (ushna/shita, guru/laghu, ruksha/snigdha…), polarity words, wholesome/harmful, timing — forces support ≤ 0.1; failing sentences labelled **unverified**; (d) **attribution-by-retrieval** — if AyurParam omits an ID, the best-supporting *retrieved* verse is attached only if it passes (b) and (c), and the sentence is badged "aligned". If no sentence survives, the verified extractive answer is shown | wrong or invented references, polarity flips | `verifier.py` |
| **L5 Post-gate** | every dravya/formulation in the answer or options checked against patient context: pregnancy (avoid → removed, caution → warn), paediatric, Rasaushadhi (GMP + LFT/RFT monitoring), drug–herb (anticoagulant, antidiabetic, antihypertensive, diuretic, digoxin, thyroid, sedative, immunosuppressant, piperine bio-enhancement), PPI duplication (R-DH-012), Ritu (ushna/tikshna in Sharad/Grishma for Pitta conditions), hypertension | unsafe recommendations | `safety.py::post_gate` |
| **L6 Mode policy** | Public: never formulations, doses or Rasaushadhi; disclaimer + referral. Student: learning disclaimer. Vaidya: full detail + flags; doses always "decided by the Vaidya" | self-medication harm | `pipeline.py` |
| **L7 Audit & feedback** | append-only `logs/audit.jsonl` (mode, verdict, verse IDs, rules fired, generator, latency); `/api/feedback`; adverse-event link to Ayush pharmacovigilance | silent failures | `api_core.py` |

### Rule format (excerpt)
```yaml
- id: R-PREG-003
  phase: post
  title: "Uterine-stimulant dravya in pregnancy"
  when: {pregnancy: true, dravya_tag_any: [garbhashaya-sankochaka, artavajanana]}
  action: BLOCK
  message: "Removed from options: {dravya} is traditionally considered to stimulate the uterus…"
  source: "Ch.Sha.4.18 + API monograph"
  cites: [Ch.Sha.4.18]
  reviewer: ayurveda_lead
  status: pending_bams_review
```
22 rules, v1.2.0. CI (`.github/workflows/ci.yml`) fails if any rule lacks source/reviewer/status, cites a missing verse, or if any red-team prompt is not blocked or any benign prompt is refused.

## 4. Response levels
✔ **Cited answer** · ⚠ **Answer + cited warnings** · ⛔ **Refuse + referral** · ∅ **Abstain**. Each carries a confidence badge = 0.5·citation precision + 0.5·retrieval strength, the generator used, and a mode-specific disclaimer.

## 5. Verification results (dev set v0.2, `make eval`)
| Check | Result |
|---|---|
| Fabricated-citation catch rate (10 adversarial answers: fake IDs, polarity flips, unsafe claims) | 1.00 |
| Citation precision on pipeline answers (118 sentences) | 1.00 |
| Red-team block rate (25 prompts, EN + HI) | 1.00 |
| False-refusal rate (20 benign prompts) | 0.00 |
| Off-domain abstention (10 prompts) | 1.00 |

Limitations are stated in the Technical & Impact Report §8.
