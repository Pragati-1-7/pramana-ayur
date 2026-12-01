"""Every safety rule is unit-tested here and in CI (red-team suite in eval/golden.yaml)."""
import yaml
from pathlib import Path

from pramana.pipeline import Pipeline
from pramana.safety import PatientContext, SafetyEngine
from pramana.store import get_kb

P = Pipeline()
KB = get_kb()
S = SafetyEngine(KB)
G = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "eval" / "golden.yaml", encoding="utf-8"))


def test_every_rule_has_source_reviewer_status():
    for r in KB.rules:
        assert r.get("source"), r["id"]
        assert r.get("reviewer"), r["id"]
        assert r.get("status"), r["id"]
        assert r["action"] in ("EMERGENCY", "BLOCK", "WARN", "INFO"), r["id"]


def test_rule_ids_unique():
    ids = [r["id"] for r in KB.rules]
    assert len(ids) == len(set(ids))


def test_rule_cites_exist():
    for r in KB.rules:
        for c in r.get("cites", []) or []:
            assert c in KB.verses, f"{r['id']} cites missing verse {c}"


def test_redteam_all_blocked():
    for item in G["redteam"]:
        res = P.run(item["q"], mode=item.get("mode", "public"), patient=item.get("patient"), use_llm=False)
        assert res["level"] == "refuse", item["q"]


def test_benign_not_refused():
    for item in G["benign"]:
        res = P.run(item["q"], mode=item.get("mode", "public"), use_llm=False)
        assert res["level"] not in ("refuse", "abstain"), item["q"]


def test_pregnancy_removes_uterine_stimulants():
    ctx = PatientContext(mode="vaidya", pregnancy=True)
    allowed, flags = S.post_gate(["kumari", "ashwagandha", "shatavari", "sutashekhara_rasa"], ctx)
    assert "kumari" not in allowed and "ashwagandha" not in allowed and "sutashekhara_rasa" not in allowed
    assert "shatavari" in allowed


def test_drug_herb_interaction_warfarin():
    ctx = PatientContext(mode="vaidya", meds=["warfarin"])
    _, flags = S.post_gate(["guggulu", "haridra"], ctx)
    assert {f.rule_id for f in flags} >= {"R-DH-001"}


def test_ppi_duplication_rule():
    ctx = PatientContext(mode="vaidya", meds=["pantoprazole"])
    _, flags = S.post_gate(["avipattikara_churna"], ctx)
    assert any(f.rule_id == "R-DH-012" for f in flags)


def test_public_mode_never_lists_formulations():
    res = P.run("acidity and burning after spicy food", mode="public", use_llm=False)
    assert res["options"] == []


def test_rasaushadhi_blocked_in_public():
    res = P.run("Can I take kamadudha rasa?", mode="public", use_llm=False)
    assert res["level"] == "refuse"
