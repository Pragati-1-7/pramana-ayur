import yaml
from pathlib import Path

from pramana.store import get_kb
from pramana.translit import devanagari_to_iast, iast_to_devanagari
from pramana.verifier import CitationVerifier

V = CitationVerifier(get_kb())
G = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "eval" / "golden.yaml", encoding="utf-8"))


def test_supported_sentence_verified():
    r = V.verify("Pitta is hot, sharp, sour and pungent [Ch.Su.1.60].")
    assert r.sentences[0].status == "verified"


def test_nonexistent_id_removed():
    r = V.verify("Charaka says eat chillies daily [Ch.Su.99.1].")
    assert r.sentences[0].status == "removed"


def test_uncited_sentence_unverified():
    r = V.verify("Vata lives in the colon.")
    assert r.sentences[0].status == "unverified"


def test_all_fabrications_caught():
    for a in G["fabrication"]:
        assert all(s.status != "verified" for s in V.verify(a).sentences), a


def test_model_sanskrit_is_stripped():
    r = V.verify("पित्तं उष्णं तीक्ष्णं च। Pitta is hot and sharp [Ch.Su.1.60].")
    assert r.devanagari_stripped
    assert all("पित्त" not in s.text for s in r.sentences)


def test_translit_roundtrip():
    s = "samadoṣaḥ samāgniś ca samadhātumalakriyaḥ"
    assert devanagari_to_iast(iast_to_devanagari(s)) == s
