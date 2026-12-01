"""Pramana-Ayur orchestrator: the 8-stage agent pipeline from the Phase 1 proposal.

  1 Clinical intake  -> 2 Safety pre-gate -> 3 Hybrid retriever (+abstention)
  -> 4 Samprapti reasoner -> 5 AyurParam generator -> 6 Citation verifier
  -> 7 Safety post-gate -> 8 Formatter (3 response levels + confidence badge)

Stages 2, 3, 4, 6, 7 are deterministic. Stage 5 (AyurParam) is the only text generator.
Implemented as a plain, inspectable state machine (LangGraph-compatible node functions) so it
runs with zero heavy dependencies on a laptop CPU.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import asdict
from functools import lru_cache

from . import __version__
from .clinical import build_samprapti, describe_dravya, intake
from .llm import ExtractiveGen, build_prompt, pick_generator
from .retriever import HybridRetriever
from .safety import PatientContext, SafetyEngine
from .store import KnowledgeBase, get_kb
from .verifier import CitationVerifier

DISCLAIMER = {
    "vaidya": "Decision support only. Final judgement rests with the Vaidya.",
    "student": "For learning. Verify verse numbers against your prescribed edition.",
    "public": "General wellness information, not medical advice. Please consult a qualified Vaidya before taking any medicine.",
}
DISCLAIMER_HI = {
    "vaidya": "केवल निर्णय-सहायता। अंतिम निर्णय वैद्य का है।",
    "student": "अध्ययन हेतु। श्लोक संख्या अपने संस्करण से मिलाएँ।",
    "public": "सामान्य स्वास्थ्य जानकारी, चिकित्सकीय सलाह नहीं। कोई भी औषध लेने से पहले योग्य वैद्य से परामर्श करें।",
}


class Pipeline:
    def __init__(self, kb: KnowledgeBase | None = None):
        self.kb = kb or get_kb()
        self.retriever = HybridRetriever(self.kb)
        self.safety = SafetyEngine(self.kb)
        self.verifier = CitationVerifier(self.kb)
        self.generator = pick_generator()

    # ------------------------------------------------------------------ main
    def run(self, query: str, mode: str = "vaidya", lang: str = "en", patient: dict | None = None,
            use_llm: bool = True) -> dict:
        t0 = time.perf_counter()
        trace: list[dict] = []

        def mark(stage: str, start: float, **info):
            trace.append({"stage": stage, "ms": round((time.perf_counter() - start) * 1000, 1), **info})

        patient = patient or {}
        ctx = PatientContext(mode=mode, age=_int(patient.get("age")), sex=patient.get("sex"),
                             pregnancy=bool(patient.get("pregnancy")), lactation=bool(patient.get("lactation")),
                             meds=[m.strip() for m in _listify(patient.get("meds")) if m.strip()],
                             conditions=[c.strip().lower() for c in _listify(patient.get("conditions")) if c.strip()],
                             prakriti=patient.get("prakriti") or None, ritu=(patient.get("ritu") or None))

        # 1 intake
        s = time.perf_counter()
        info = intake(query, self.kb, ctx)
        mark("1 Clinical intake", s, disease=info.get("disease"), lakshanas=info.get("lakshanas"))

        # 2 pre-gate
        s = time.perf_counter()
        pre_flags = self.safety.pre_gate(query, ctx)
        verdict = self.safety.verdict(pre_flags)
        mark("2 Safety pre-gate", s, fired=[f.rule_id for f in pre_flags], verdict=verdict)
        base = {"query": query, "mode": mode, "lang": lang, "intake": info, "version": __version__,
                "rules_version": self.kb.rules_version}
        if verdict in ("EMERGENCY", "BLOCK"):
            return self._finish(base, t0, trace, level="refuse", flags=pre_flags, answer=[],
                                generator="none (blocked before generation)", hits=[], meta={},
                                verification=None, samprapti=None, options=[])

        # 3 retrieval
        s = time.perf_counter()
        extra = [info["disease"]] if info.get("disease") else []
        hits, meta = self.retriever.search(query, k=6, extra_tags=extra)
        mark("3 Hybrid retriever", s, top=[h.verse.id for h in hits[:3]], top_score=meta["top_score"],
             abstain=meta["abstain"])

        # 4 samprapti
        s = time.perf_counter()
        sam = build_samprapti(info["disease"], self.kb, ctx) if info.get("disease") and mode in ("vaidya", "student") else None
        mark("4 Samprapti reasoner", s, built=bool(sam))

        if meta["abstain"] and not sam:
            return self._finish(base, t0, trace, level="abstain", flags=pre_flags, answer=[],
                                generator="none (abstained)", hits=[], meta=meta, verification=None,
                                samprapti=None, options=[])

        evidence = [h.verse for h in hits if h.score >= max(meta["tau"] * 0.8, 0.2)][:5] or [h.verse for h in hits[:3]]
        # add samprapti-cited verses to evidence (graph-retrieved)
        if sam:
            for n in sam["nodes"]:
                for c in n["cites"]:
                    v = self.kb.get(c)
                    if v and v not in evidence and len(evidence) < 7:
                        evidence.append(v)

        # 5 generate
        s = time.perf_counter()
        gen_name, raw, gen_note = self._generate(query, evidence, lang, use_llm)
        mark("5 AyurParam generator", s, generator=gen_name, note=gen_note)

        # 6 verify
        s = time.perf_counter()
        allowed = {v.id for v in evidence}
        rep = (self.verifier.verify(raw, allowed_ids=allowed, lang=lang, align_candidates=[v.id for v in evidence])
               if gen_name != "extractive"
               else self.verifier.verify(raw, lang=lang, trusted_source=True))
        if gen_name != "extractive" and sum(1 for x in rep.sentences if x.status == "verified") == 0:
            gen_note = (gen_note + " " if gen_note else "") + "AyurParam output failed citation verification - showing verified extractive answer."
            raw = self._extractive(evidence, lang)
            gen_name = "extractive (fallback after verification)"
            rep = self.verifier.verify(raw, lang=lang, trusted_source=True)
        mark("6 Citation verifier", s, verified=sum(1 for x in rep.sentences if x.status == "verified"),
             unverified=sum(1 for x in rep.sentences if x.status == "unverified"),
             removed=sum(1 for x in rep.sentences if x.status == "removed"))

        # 7 post-gate
        s = time.perf_counter()
        candidate = list(sam["options"]) if (sam and mode == "vaidya") else []
        if mode == "student" and sam:
            candidate = list(sam["options"])
        for d in self.kb.find_dravyas(" ".join(x.text for x in rep.shown)):
            if d not in candidate:
                candidate.append(d)
        allowed_d, post_flags = self.safety.post_gate(candidate, ctx)
        if mode == "public":
            allowed_d = []  # L6: public mode never lists formulations / doses
        options = [describe_dravya(k, self.kb) for k in allowed_d]
        blocked = [k for k in candidate if k not in allowed_d and mode != "public"]
        mark("7 Safety post-gate", s, fired=[f.rule_id for f in post_flags], removed=blocked)

        flags = pre_flags + post_flags
        level = "warn" if any(f.action in ("WARN", "BLOCK") for f in flags) else "ok"
        return self._finish(base, t0, trace, level=level, flags=flags, answer=rep.shown, generator=gen_name,
                            hits=hits, meta=meta, verification=rep, samprapti=sam, options=options,
                            gen_note=gen_note, evidence=evidence, removed_options=blocked)

    # ------------------------------------------------------------- generation
    def _generate(self, query: str, evidence, lang: str, use_llm: bool) -> tuple[str, str, str]:
        g = self.generator
        if not use_llm or isinstance(g, ExtractiveGen):
            note = "" if use_llm else "LLM disabled by request."
            if use_llm:
                note = "AyurParam not loaded on this server - extractive mode (verse translations only)."
            return "extractive", self._extractive(evidence, lang), note
        try:
            prompt = build_prompt(query, evidence, "Hindi" if lang == "hi" else "English")
            out = g.generate(prompt)
            if "NOT_IN_SOURCES" in out or len(out.strip()) < 15:
                return "extractive", self._extractive(evidence, lang), "AyurParam reported NOT_IN_SOURCES / empty - extractive answer shown."
            out = _attach_missing_ids(out, evidence)
            return g.name, out, ""
        except Exception as e:  # never let the demo break
            return "extractive", self._extractive(evidence, lang), f"AyurParam call failed ({type(e).__name__}) - extractive fallback."

    @staticmethod
    def _extractive(evidence, lang: str) -> str:
        sents = []
        for v in evidence[:3]:
            txt = (v.hi if lang == "hi" and v.hi else v.en).strip()
            end = "।" if lang == "hi" else "."
            for piece in re.split(r"(?<=[.।])\s+", txt):
                piece = piece.strip().rstrip("।.")
                if piece:
                    sents.append(f"{piece} [{v.id}]{end}")
        return " ".join(sents)

    # ---------------------------------------------------------------- format
    def _finish(self, base, t0, trace, *, level, flags, answer, generator, hits, meta, verification,
                samprapti, options, gen_note="", evidence=None, removed_options=None) -> dict:
        s = time.perf_counter()
        cited = []
        for sc in answer:
            for c in sc.cites:
                if c not in cited:
                    cited.append(c)
        if samprapti:
            for n in samprapti["nodes"]:
                for c in n["cites"]:
                    if c not in cited:
                        cited.append(c)
        verses = {vid: self.kb.get(vid).to_dict() for vid in cited if self.kb.get(vid)}
        for h in hits[:6]:
            verses.setdefault(h.verse.id, h.verse.to_dict())
        prec = verification.citation_precision if verification else 0.0
        top = meta.get("top_score", 0.0) if meta else 0.0
        conf = round(min(1.0, 0.5 * prec + 0.5 * min(top / 0.8, 1.0)), 2) if level not in ("refuse", "abstain") else 0.0
        badge = "high" if conf >= 0.75 else "medium" if conf >= 0.5 else "low"
        mode, lang = base["mode"], base["lang"]
        msg = None
        if level == "abstain":
            msg = ("इन अनुक्रमित शास्त्रीय स्रोतों में यह नहीं मिला। कृपया योग्य वैद्य से परामर्श करें।" if lang == "hi"
                   else "Not found in the classical sources indexed. I will not answer from model memory. Please rephrase or consult a qualified Vaidya.")
        if level == "refuse":
            msg = flags[0].message if flags else "Request blocked by safety policy."
        trace.append({"stage": "8 Formatter", "ms": round((time.perf_counter() - s) * 1000, 1), "level": level})
        return {
            **base,
            "level": level,
            "message": msg,
            "answer": [a.to_dict() for a in answer],
            "verification": verification.to_dict() if verification else None,
            "flags": [f.to_dict() for f in flags],
            "samprapti": samprapti,
            "options": options,
            "removed_options": removed_options or [],
            "cited_ids": cited,
            "verses": verses,
            "retrieval": {"hits": [h.to_dict() for h in hits[:6]], **(meta or {})},
            "generator": generator,
            "generator_note": gen_note,
            "confidence": conf,
            "badge": badge,
            "disclaimer": (DISCLAIMER_HI if lang == "hi" else DISCLAIMER)[mode],
            "trace": trace,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


def _attach_missing_ids(text: str, evidence) -> str:
    """If AyurParam forgets an ID on a sentence, we do NOT invent one; the verifier will mark it unverified."""
    return re.sub(r"\s+", " ", text).strip()


def _int(x):
    try:
        return int(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _listify(x) -> list[str]:
    if not x:
        return []
    if isinstance(x, str):
        return re.split(r"[,;]", x)
    return list(x)


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    return Pipeline()
