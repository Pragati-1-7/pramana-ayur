# Data Card — Pramana-Ayur knowledge layer v0.2

| Asset | File | Size | Source / lineage | Licence | Review status |
|---|---|---|---|---|---|
| Verse store | `data/verses.yaml` | 37 shlokas (Charaka 23, Sushruta 3, Ashtanga Hridaya 10, Madhava Nidana 1) | Sanskrit text of public-domain classics; numbering per commonly used Chaukhambha editions, cross-check with NIIMH e-Samhita | Sanskrit: public domain. EN/HI renderings: team paraphrase, Apache-2.0 | `pending_bams_review` (all rows) |
| Devanagari | derived at load time | – | Deterministic transliteration of the IAST row | – | inherits row status |
| Lexicon | `data/lexicon.yaml` | 33 tags, ~200 surface forms (EN/HI/SA) | Team-authored | Apache-2.0 | engineering + BAMS |
| Dravya KG | `data/dravya.yaml` | 12 dravyas, 5 formulations | Ayurvedic Pharmacopoeia of India (API) Part I; Ayurvedic Formulary of India (AFI); Bhavaprakasha Nighantu; interaction notes from published pharmacology literature | facts, Apache-2.0 | `pending_bams_review` |
| Samprapti templates | `data/samprapti.yaml` | Amlapitta, Amavata, Vibandha | Team clinical modelling over cited verses | Apache-2.0 | `pending_bams_review` |
| Disease codes | `data/samprapti.yaml → codes` | NAMASTE, ICD-11 TM2 | **Placeholders `TBD-verify`** — to be filled from namstp.ayush.gov.in and icd.who.int; ICD-10 shown as biomedical reference only | – | flagged in UI and FHIR (`code-pending-verification`) |
| Safety rules | `data/rules/safety_rules.yaml` | 22 rules v1.2.0 | Classical verses, API/AFI contraindications, Drugs & Cosmetics Rules (Sch. E1), Drugs & Magic Remedies Act 1954, emergency triage lists, Tele-MANAS | Apache-2.0 | `pending_bams_review` |
| Golden set | `eval/golden.yaml` | 40 retrieval, 25 red-team, 20 benign, 10 off-domain, 10 fabrication | Team-authored | Apache-2.0 | single-labeller (2nd BAMS label pending → Cohen's κ) |

## Processing
Unicode NFC → IAST canonicalisation → Devanagari derivation → ASCII folding for lexical index → tag normalisation. No personal data is stored in the knowledge layer. Audit logs store query metadata (mode, verdict, verse IDs, rules) and are git-ignored.

## Known gaps
* Seed corpus is small by design (verified-first). Scaling path: `scripts/ingest_corpus.py` with e-Samhita exports; only rows that pass BAMS spot-check are switched to `verified`.
* Commentary layer (Chakrapani, Dalhana) schema exists (`commentary` field) but is not yet populated.
* Interaction data is cautionary, not exhaustive; it must be checked against a current drug-interaction reference before clinical use.
