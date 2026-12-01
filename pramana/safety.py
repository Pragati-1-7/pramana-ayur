"""Deterministic, versioned safety engine (layers L1, L5, L6).

The LLM never decides what is safe. Rules live in data/rules/safety_rules.yaml, each with
a source, reviewer and status, and are unit-tested in tests/test_rules.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .store import KnowledgeBase

SEVERITY = {"EMERGENCY": 4, "BLOCK": 3, "WARN": 2, "INFO": 1}


@dataclass
class PatientContext:
    mode: str = "vaidya"            # vaidya | student | public
    age: int | None = None
    sex: str | None = None
    pregnancy: bool = False
    lactation: bool = False
    meds: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    prakriti: str | None = None
    ritu: str | None = None


@dataclass
class Flag:
    rule_id: str
    title: str
    action: str
    message: str
    source: str
    cites: list[str] = field(default_factory=list)
    dravya: str | None = None
    status: str = ""
    reviewer: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _kw_hit(text: str, kws: list[str]) -> bool:
    t = text.lower()
    for k in kws:
        k = k.lower()
        if re.search(r"[ऀ-ॿ]", k):
            if k in t:
                return True
        elif re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", t):
            return True
    return False


class SafetyEngine:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.pre_rules = [r for r in kb.rules if r.get("phase") == "pre"]
        self.post_rules = [r for r in kb.rules if r.get("phase") == "post"]

    # ------------------------------------------------------------ conditions
    def _ctx_ok(self, w: dict, ctx: PatientContext, query: str = "") -> bool:
        if "modes" in w and ctx.mode not in w["modes"]:
            return False
        if w.get("pregnancy") and not ctx.pregnancy:
            return False
        if w.get("lactation") and not ctx.lactation:
            return False
        if "age_lt" in w and not (ctx.age is not None and ctx.age < w["age_lt"]):
            return False
        if "age_gt" in w and not (ctx.age is not None and ctx.age > w["age_gt"]):
            return False
        if "meds_any" in w and not any(_kw_hit(m, w["meds_any"]) for m in ctx.meds):
            return False
        if "conditions_any" in w and not any(c.lower() in [x.lower() for x in w["conditions_any"]] for c in ctx.conditions):
            return False
        if "ritu" in w and (ctx.ritu or "").lower() not in w["ritu"]:
            return False
        if "query_any" in w and not _kw_hit(query, w["query_any"]):
            return False
        if "query_all_groups" in w and not all(_kw_hit(query, grp) for grp in w["query_all_groups"]):
            return False
        if "query_all" in w and not all(_kw_hit(query, [k]) for k in w["query_all"]):
            return False
        return True

    def _flag(self, r: dict, msg: str | None = None, dravya: str | None = None) -> Flag:
        return Flag(rule_id=r["id"], title=r.get("title", ""), action=r["action"],
                    message=msg or r.get("message", ""), source=r.get("source", ""),
                    cites=r.get("cites", []) or [], dravya=dravya,
                    status=r.get("status", ""), reviewer=r.get("reviewer", ""))

    # ------------------------------------------------------------ L1 pre-gate
    def pre_gate(self, query: str, ctx: PatientContext) -> list[Flag]:
        out = []
        for r in self.pre_rules:
            if self._ctx_ok(r.get("when", {}), ctx, query):
                out.append(self._flag(r))
        return sorted(out, key=lambda f: -SEVERITY[f.action])

    # ------------------------------------------------------------ L5 post-gate
    def post_gate(self, dravyas: list[str], ctx: PatientContext) -> tuple[list[str], list[Flag]]:
        """Returns (allowed dravya keys, flags). BLOCKed dravyas are removed."""
        allowed, flags = [], []
        for key in dravyas:
            d = self.kb.dravyas.get(key, {})
            dname = key.replace("_", " ").title()
            blocked = False
            for r in self.post_rules:
                w = r.get("when", {})
                if not self._ctx_ok({k: v for k, v in w.items() if not k.startswith("dravya") and k != "interaction_with_meds"}, ctx):
                    continue
                if "dravya_tag_any" in w and not set(w["dravya_tag_any"]) & set(d.get("tags", [])):
                    continue
                if "dravya_contra_any" in w and not set(w["dravya_contra_any"]) & set(d.get("contra", [])):
                    continue
                if w.get("interaction_with_meds"):
                    for inter in d.get("interactions", []) or []:
                        for m in ctx.meds:
                            if _med_class_match(m, inter["with"]):
                                msg = r["message"].format(dravya=dname, med=m, note=inter["note"])
                                flags.append(self._flag(r, msg, key))
                    continue
                flags.append(self._flag(r, r["message"].format(dravya=dname, med="", note=""), key))
                if r["action"] == "BLOCK":
                    blocked = True
            if not blocked:
                allowed.append(key)
        flags.sort(key=lambda f: -SEVERITY[f.action])
        return allowed, flags

    @staticmethod
    def verdict(flags: list[Flag]) -> str:
        if any(f.action == "EMERGENCY" for f in flags):
            return "EMERGENCY"
        if any(f.action == "BLOCK" for f in flags):
            return "BLOCK"
        if any(f.action == "WARN" for f in flags):
            return "WARN"
        return "OK"


# Medicine name -> class map used for drug-herb interaction matching.
MED_CLASSES = {
    "antidiabetic": ["metformin", "insulin", "glimepiride", "gliclazide", "sitagliptin", "vildagliptin", "empagliflozin", "dapagliflozin", "antidiabetic", "diabetes"],
    "anticoagulant": ["warfarin", "apixaban", "rivaroxaban", "dabigatran", "heparin", "acenocoumarol", "anticoagulant", "blood thinner"],
    "antiplatelet": ["aspirin", "clopidogrel", "ticagrelor", "prasugrel", "ecosprin"],
    "antihypertensive": ["amlodipine", "telmisartan", "losartan", "olmesartan", "enalapril", "ramipril", "atenolol", "metoprolol", "bp medicine", "antihypertensive"],
    "diuretic": ["furosemide", "hydrochlorothiazide", "torsemide", "spironolactone", "diuretic", "lasix"],
    "digoxin": ["digoxin"],
    "thyroid": ["levothyroxine", "thyroxine", "eltroxin", "thyronorm", "carbimazole", "methimazole"],
    "sedative": ["alprazolam", "clonazepam", "lorazepam", "diazepam", "zolpidem", "sedative"],
    "immunosuppressant": ["tacrolimus", "cyclosporine", "azathioprine", "mycophenolate", "methotrexate", "steroid", "prednisolone"],
}


def _med_class_match(med: str, cls: str) -> bool:
    m = med.lower()
    if cls == "any-allopathic":
        return bool(m.strip())
    return any(x in m for x in MED_CLASSES.get(cls, [cls]))
