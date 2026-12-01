"""Clinical intake agent, Ritu calculator, Samprapti reasoner and formulation options."""
from __future__ import annotations

import datetime as dt
import re

from .safety import PatientContext
from .store import KnowledgeBase

RITU_BY_MONTH = {  # approximate Indian seasons (two months each, mid-month boundaries simplified)
    1: "shishira", 2: "shishira", 3: "vasanta", 4: "vasanta", 5: "grishma", 6: "grishma",
    7: "varsha", 8: "varsha", 9: "sharad", 10: "sharad", 11: "hemanta", 12: "hemanta",
}
RITU_INFO = {
    "shishira": {"en": "Shishira (late winter)", "hi": "शिशिर", "dosha": "Kapha sanchaya"},
    "vasanta": {"en": "Vasanta (spring)", "hi": "वसन्त", "dosha": "Kapha prakopa"},
    "grishma": {"en": "Grishma (summer)", "hi": "ग्रीष्म", "dosha": "Vata sanchaya"},
    "varsha": {"en": "Varsha (monsoon)", "hi": "वर्षा", "dosha": "Vata prakopa, Pitta sanchaya"},
    "sharad": {"en": "Sharad (autumn)", "hi": "शरद", "dosha": "Pitta prakopa"},
    "hemanta": {"en": "Hemanta (early winter)", "hi": "हेमन्त", "dosha": "Agni strong; Pitta prashamana"},
}


def current_ritu(date: dt.date | None = None) -> str:
    d = date or dt.date.today()
    return RITU_BY_MONTH[d.month]


def intake(query: str, kb: KnowledgeBase, ctx: PatientContext) -> dict:
    """Extract structured signals from free text (schema-checked; AyurParam can refine this)."""
    q = query.lower()
    # age
    if ctx.age is None:
        m = re.search(r"(\d{1,3})\s*(?:-|\s)?(?:year|yr|y/o|yo|years|वर्ष|साल)", q)
        if m:
            ctx.age = int(m.group(1))
        elif re.search(r"\b(infant|baby|newborn|शिशु)\b", q):
            ctx.age = 0
        elif re.search(r"\b(child|kid|बच्चा|बच्चे)\b", q):
            ctx.age = 6
    if not ctx.pregnancy and re.search(r"pregnan|गर्भवती|garbhini|trimester|expecting a baby", q):
        ctx.pregnancy = True
    if not ctx.lactation and re.search(r"breastfeed|lactating|स्तनपान", q):
        ctx.lactation = True
    # meds mentioned in text
    for med in ["ppi", "pantoprazole", "omeprazole", "metformin", "insulin", "warfarin", "aspirin", "levothyroxine",
                "thyroxine", "amlodipine", "telmisartan", "clopidogrel", "alprazolam", "prednisolone", "furosemide"]:
        if re.search(r"\b" + med + r"\b", q) and med not in [m.lower() for m in ctx.meds]:
            ctx.meds.append(med)
    for cond in ["hypertension", "high bp", "diabetes"]:
        if cond in q and cond not in ctx.conditions:
            ctx.conditions.append(cond)
    # prakriti
    m = re.search(r"(vata|pitta|kapha)(?:\s*-\s*|\s+)?(vata|pitta|kapha)?\s*prakriti", q)
    if m and not ctx.prakriti:
        ctx.prakriti = "-".join(x for x in m.groups() if x).title()
    if not ctx.ritu:
        for r in RITU_INFO:
            if r in q:
                ctx.ritu = r
        ctx.ritu = ctx.ritu or current_ritu()
    # lakshana -> dosha hypothesis
    dosha_votes = {"vata": 0, "pitta": 0, "kapha": 0}
    lakshanas = []
    for l, d in (kb.lexicon.get("lakshana_dosha") or {}).items():
        if l in q:
            dosha_votes[d] += 1
            lakshanas.append(l)
    # disease detection
    disease = None
    best = 0
    for key, d in kb.samprapti.items():
        hits = sum(1 for t in d.get("triggers", []) if t.lower() in q)
        if hits > best:
            disease, best = key, hits
    if disease and disease not in ctx.conditions:
        ctx.conditions.append(disease)
    total = sum(dosha_votes.values())
    gauge = {k: (round(v / total, 2) if total else 0.0) for k, v in dosha_votes.items()}
    return {"age": ctx.age, "pregnancy": ctx.pregnancy, "lactation": ctx.lactation, "meds": ctx.meds,
            "conditions": ctx.conditions, "prakriti": ctx.prakriti, "ritu": ctx.ritu,
            "ritu_info": RITU_INFO.get(ctx.ritu or "", {}), "lakshanas": lakshanas,
            "dosha_hypothesis": gauge, "disease": disease}


def build_samprapti(disease: str, kb: KnowledgeBase, ctx: PatientContext) -> dict | None:
    d = kb.samprapti.get(disease)
    if not d:
        return None
    nodes = []
    for n in d["nodes"]:
        cites = [c for c in n.get("cites", []) if c in kb.verses]
        nodes.append({"step": n["step"], "value": n["value"], "cites": cites,
                      "status": "cited" if cites else "unverified (needs reviewer citation)"})
    kala = None
    if d.get("kala_note") and d["kala_note"].get("ritu") == ctx.ritu:
        kala = d["kala_note"]
    return {"disease": disease, "name": d["name"], "codes": d.get("codes", {}), "nodes": nodes,
            "kala_note": kala, "chikitsa_sutra": d.get("chikitsa_sutra", []), "options": d.get("options", [])}


def describe_dravya(key: str, kb: KnowledgeBase) -> dict:
    d = kb.dravyas.get(key, {})
    dk = d.get("dosha_karma", [])
    anupana = next((kb.anupana[x] for x in dk if x in kb.anupana), None)
    return {"key": key, "name": key.replace("_", " ").title(), "names": d.get("names", {}),
            "formulation": bool(d.get("formulation")), "rasa": d.get("rasa", []), "guna": d.get("guna", []),
            "virya": d.get("virya"), "vipaka": d.get("vipaka"), "dosha_karma": dk, "karma": d.get("karma", []),
            "tags": d.get("tags", []), "anupana": anupana, "source": d.get("source", "")}
