"""FHIR R4 export (ABDM-ready shape) for a Vaidya consultation.

Produces a `document` Bundle with Composition, Patient (de-identified), Condition coded in
NAMASTE + ICD-11 TM2 (codes come from data/samprapti.yaml and must be verified against the
official portals before production use), MedicationRequest(s) and a Provenance resource that
lists every verse ID and safety rule used. Profiles follow the ABDM / NRCES "OPConsultRecord"
structure; validation against the NRCES IG is a deployment step.
"""
from __future__ import annotations

import datetime as dt
import uuid

NAMASTE_SYSTEM = "https://namaste.ayush.gov.in/codes"
ICD11_SYSTEM = "http://id.who.int/icd/release/11/mms"


def _ref(rtype: str, rid: str) -> dict:
    return {"reference": f"urn:uuid:{rid}", "type": rtype}


def build_bundle(result: dict) -> dict:
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    ids = {k: str(uuid.uuid4()) for k in ["comp", "pat", "cond", "prov"]}
    intake = result.get("intake", {})
    sam = result.get("samprapti") or {}
    codes = sam.get("codes", {})
    entries = []

    patient = {"resourceType": "Patient", "id": ids["pat"],
               "extension": [{"url": "urn:pramana:age-years", "valueInteger": intake.get("age")}] if intake.get("age") is not None else [],
               "gender": "unknown"}
    entries.append(patient)

    cond_coding = []
    if codes.get("namaste"):
        cond_coding.append({"system": NAMASTE_SYSTEM, "code": codes["namaste"], "display": sam.get("name", {}).get("en", "")})
    if codes.get("icd11_tm2"):
        cond_coding.append({"system": ICD11_SYSTEM, "code": codes["icd11_tm2"], "display": sam.get("name", {}).get("en", "")})
    condition = {"resourceType": "Condition", "id": ids["cond"], "subject": _ref("Patient", ids["pat"]),
                 "code": {"coding": cond_coding, "text": sam.get("name", {}).get("en", result.get("query", ""))},
                 "note": [{"text": "Samprapti: " + " -> ".join(f"{n['step']}: {n['value']}" for n in sam.get("nodes", []))}] if sam else [],
                 "recordedDate": now}
    if any("TBD" in str(c.get("code")) for c in cond_coding):
        condition["meta"] = {"tag": [{"system": "urn:pramana", "code": "code-pending-verification"}]}
    entries.append(condition)

    med_ids = []
    for opt in result.get("options", []):
        mid = str(uuid.uuid4())
        med_ids.append(mid)
        entries.append({"resourceType": "MedicationRequest", "id": mid, "status": "draft", "intent": "proposal",
                        "subject": _ref("Patient", ids["pat"]), "reasonReference": [_ref("Condition", ids["cond"])],
                        "medicationCodeableConcept": {"text": opt["name"]},
                        "dosageInstruction": [{"text": f"Dose to be decided by the Vaidya. Anupana: {opt.get('anupana') or 'as advised'}"}],
                        "note": [{"text": "; ".join(f["message"] for f in result.get("flags", []) if f.get("dravya") == opt["key"])}]})

    comp = {"resourceType": "Composition", "id": ids["comp"], "status": "preliminary",
            "type": {"text": "OP Consultation (Ayurveda) - decision support draft"},
            "subject": _ref("Patient", ids["pat"]), "date": now, "title": "Pramana-Ayur consultation summary",
            "author": [{"display": "Pramana-Ayur decision support (requires Vaidya sign-off)"}],
            "section": [
                {"title": "Chief complaint", "text": {"status": "generated", "div": f"<div>{_esc(result.get('query', ''))}</div>"}},
                {"title": "Assessment", "entry": [_ref("Condition", ids["cond"])]},
                {"title": "Plan (proposed)", "entry": [_ref("MedicationRequest", m) for m in med_ids]},
                {"title": "Safety flags", "text": {"status": "generated", "div": "<div>" + _esc(" | ".join(f["rule_id"] + ": " + f["message"] for f in result.get("flags", []))) + "</div>"}},
                {"title": "Disclaimer", "text": {"status": "generated", "div": "<div>Decision support only. Final judgement rests with the Vaidya.</div>"}},
            ]}
    entries.insert(0, comp)

    prov = {"resourceType": "Provenance", "id": ids["prov"], "recorded": now,
            "target": [_ref("Composition", ids["comp"])],
            "agent": [{"who": {"display": f"Pramana-Ayur {result.get('version', '')} / generator: {result.get('generator', '')}"}}],
            "entity": [{"role": "source", "what": {"display": f"verse {v}"}} for v in result.get("cited_ids", [])]
            + [{"role": "source", "what": {"display": f"safety-rule {f['rule_id']}"}} for f in result.get("flags", [])]}
    entries.append(prov)

    return {"resourceType": "Bundle", "id": str(uuid.uuid4()), "type": "document", "timestamp": now,
            "entry": [{"fullUrl": f"urn:uuid:{e['id']}", "resource": e} for e in entries]}


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
