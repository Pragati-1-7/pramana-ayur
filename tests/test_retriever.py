from pramana.retriever import HybridRetriever
from pramana.store import get_kb

R = HybridRetriever(get_kb())


def test_crosslingual_hindi():
    hits, _ = R.search("दिनचर्या में कब उठना चाहिए")
    assert hits[0].verse.id == "AH.Su.2.1"


def test_iast_query():
    hits, _ = R.search("samadoṣaḥ samāgniś")
    assert hits[0].verse.id == "Su.Su.15.41"


def test_colloquial_synonym():
    hits, meta = R.search("I get heartburn and sour burps")
    assert "amlapitta" in meta["tags"]


def test_off_domain_abstains():
    for q in ["what is quantum computing", "best stock to buy today", "recipe for chocolate cake"]:
        _, meta = R.search(q)
        assert meta["abstain"], q
