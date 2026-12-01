"""Framework-independent request handlers (used by the FastAPI app and the zero-dependency server)."""
from __future__ import annotations

import datetime as dt
import json
import os
import random
from pathlib import Path

from . import __version__
from .fhir import build_bundle
from .pipeline import get_pipeline
from .store import DATA_DIR

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = Path(os.environ.get("PRAMANA_LOGS", ROOT / "logs"))


def _audit(kind: str, payload: dict) -> None:
    """Safety layer L7: append-only audit log (verse IDs + rules fired, no free-text PII beyond the query)."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / f"{kind}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": dt.datetime.now().isoformat(), **payload}, ensure_ascii=False) + "\n")
    except Exception:
        pass


def health() -> dict:
    p = get_pipeline()
    return {"status": "ok", "version": __version__, "generator": p.generator.name,
            "verses": len(p.kb.verses), "rules": len(p.kb.rules), "rules_version": p.kb.rules_version,
            "dravyas": len(p.kb.dravyas), "samprapti_templates": len(p.kb.samprapti),
            "dense_index": p.retriever.dense is not None, "nli": p.verifier.nli is not None}


def ask(body: dict) -> dict:
    p = get_pipeline()
    q = (body.get("query") or "").strip()[:2000]
    if not q:
        return {"error": "empty query"}
    mode = body.get("mode", "vaidya")
    if mode not in ("vaidya", "student", "public"):
        mode = "vaidya"
    lang = body.get("lang", "en") if body.get("lang") in ("en", "hi") else "en"
    res = p.run(q, mode=mode, lang=lang, patient=body.get("patient") or {}, use_llm=body.get("use_llm", True))
    _audit("audit", {"mode": mode, "level": res["level"], "cited": res["cited_ids"],
                     "rules": [f["rule_id"] for f in res["flags"]], "generator": res["generator"],
                     "latency_ms": res["latency_ms"]})
    return res


def verse(vid: str) -> dict:
    v = get_pipeline().kb.get(vid)
    return v.to_dict() if v else {"error": f"verse {vid} not in store"}


def verses() -> dict:
    kb = get_pipeline().kb
    return {"verses": [v.to_dict() for v in kb.verses.values()]}


def search(q: str, k: int = 8) -> dict:
    p = get_pipeline()
    hits, meta = p.retriever.search(q, k=k)
    return {"query": q, "meta": meta, "hits": [{**h.to_dict(), "verse": h.verse.to_dict()} for h in hits]}


def rules() -> dict:
    kb = get_pipeline().kb
    return {"version": kb.rules_version, "rules": kb.rules}


def graph() -> dict:
    """Knowledge-graph view: Dravya -> property / dosha-karma / contraindication edges, each with source."""
    kb = get_pipeline().kb
    nodes, edges = {}, []

    def node(i, t):
        nodes.setdefault(i, {"id": i, "type": t})

    for key, d in kb.dravyas.items():
        node(key, "formulation" if d.get("formulation") else "dravya")
        for rel in ("rasa", "guna"):
            for x in d.get(rel, []) or []:
                node(f"{rel}:{x}", rel)
                edges.append({"from": key, "to": f"{rel}:{x}", "rel": rel, "source": d.get("source")})
        for rel in ("virya", "vipaka"):
            if d.get(rel):
                node(f"{rel}:{d[rel]}", rel)
                edges.append({"from": key, "to": f"{rel}:{d[rel]}", "rel": rel, "source": d.get("source")})
        for x in d.get("dosha_karma", []) or []:
            node(x, "dosha_karma")
            edges.append({"from": key, "to": x, "rel": "dosha_karma", "source": d.get("source")})
        for x in d.get("contra", []) or []:
            node(f"contra:{x}", "contraindication")
            edges.append({"from": key, "to": f"contra:{x}", "rel": "contraindicated", "source": d.get("source")})
    for dis, s in kb.samprapti.items():
        node(dis, "roga")
        for o in s.get("options", []):
            edges.append({"from": o, "to": dis, "rel": "used_in", "source": "samprapti.yaml"})
    return {"nodes": list(nodes.values()), "edges": edges}


def dravya(key: str) -> dict:
    from .clinical import describe_dravya
    kb = get_pipeline().kb
    if key not in kb.dravyas:
        return {"error": "unknown dravya"}
    d = describe_dravya(key, kb)
    d["interactions"] = kb.dravyas[key].get("interactions", [])
    d["contra"] = kb.dravyas[key].get("contra", [])
    return d


def fhir(body: dict) -> dict:
    return build_bundle(body.get("result", body))


def quiz() -> dict:
    kb = get_pipeline().kb
    vs = [v for v in kb.verses.values() if v.en]
    v = random.choice(vs)
    others = random.sample([x for x in vs if x.id != v.id], 3)
    opts = [v.id] + [o.id for o in others]
    random.shuffle(opts)
    return {"question": "Which verse says: “" + v.en + "”", "options": opts, "answer": v.id,
            "iast": v.iast, "devanagari": v.devanagari}


def generate(body: dict) -> dict:
    """Remote-generation endpoint so a GPU box can serve AyurParam to a CPU-hosted UI."""
    from .llm import TransformersGen
    g = TransformersGen()
    return {"text": g.generate(body["prompt"], int(body.get("max_new_tokens", 220)))}


def metrics() -> dict:
    p = ROOT / "eval" / "results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"error": "run `python -m eval.run_eval` first"}


def feedback(body: dict) -> dict:
    _audit("feedback", {k: body.get(k) for k in ("query", "rating", "comment", "rule_id", "verse_id", "adverse_event")})
    return {"ok": True}


def data_lineage() -> dict:
    kb = get_pipeline().kb
    by_text: dict[str, dict] = {}
    for v in kb.verses.values():
        t = by_text.setdefault(v.text_name, {"verses": 0, "pending_review": 0})
        t["verses"] += 1
        t["pending_review"] += v.review_status != "verified"
    return {"data_dir": str(DATA_DIR), "texts": by_text}
