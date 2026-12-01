"""Sentence-level citation verifier (safety layer L3 + L4).

Contract: every sentence shown to the user must cite a verse ID that (a) exists in the
verse store and (b) supports the sentence. Otherwise the sentence is dropped (invalid ID)
or labelled "unverified" (no / weak support).

Support score = max over cited verses of a blend of
  * content-word recall of the sentence against the verse translation + tags (synonym-aware)
  * character n-gram cosine (robust to Sanskrit spellings)
  * optional multilingual NLI entailment probability (PRAMANA_NLI=1, transformers required)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

from .retriever import char_ngrams, tokenize
from .store import VERSE_ID_RE, KnowledgeBase
from .translit import strip_devanagari

SUPPORT_THRESHOLD = float(os.environ.get("PRAMANA_SUPPORT", "0.35"))
_ID_BRACKET = re.compile(r"\[\s*((?:Ch|Su|AH|AS|MN|BP)\.[A-Za-z0-9.\- ,;]+?)\s*\]")


@dataclass
class SentenceCheck:
    text: str
    cites: list[str]
    status: str               # verified | unverified | removed
    support: float = 0.0
    reason: str = ""
    best_cite: str | None = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class VerificationReport:
    sentences: list[SentenceCheck] = field(default_factory=list)
    devanagari_stripped: bool = False

    @property
    def shown(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if s.status != "removed"]

    @property
    def citation_precision(self) -> float:
        cited = [s for s in self.sentences if s.cites]
        if not cited:
            return 0.0
        return sum(1 for s in cited if s.status == "verified") / len(cited)

    def to_dict(self) -> dict:
        n = len(self.sentences)
        return {
            "sentences": [s.to_dict() for s in self.sentences],
            "n_total": n,
            "n_verified": sum(1 for s in self.sentences if s.status == "verified"),
            "n_unverified": sum(1 for s in self.sentences if s.status == "unverified"),
            "n_removed": sum(1 for s in self.sentences if s.status == "removed"),
            "citation_precision": round(self.citation_precision, 3),
            "devanagari_stripped": self.devanagari_stripped,
        }


def strip_sanskrit_like(text: str) -> str:
    """For Hindi answers: drop any model-written span that looks like a shloka (danda/visarga-heavy)."""
    out = []
    for seg in re.split(r"(?<=[।.!?])\s+", text):
        if "॥" in seg or len(re.findall(r"[\u0900-\u097F]+ः", seg)) >= 3:
            continue
        out.append(seg)
    return " ".join(out)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    # split after ., ?, ! or ] followed by space+capital/quote; keep bracket IDs attached
    parts = re.split(r"(?<=[.!?\u0964])\s+(?=[A-Z\"'(\u0900-\u097F])|(?<=\])\s*(?=[A-Z\u0900-\u097F])", text)
    return [p.strip() for p in parts if p and len(p.strip()) > 3]


def extract_ids(sentence: str) -> list[str]:
    ids: list[str] = []
    for grp in _ID_BRACKET.findall(sentence):
        for piece in re.split(r"[,;]", grp):
            piece = piece.strip().rstrip(".")
            if VERSE_ID_RE.fullmatch(piece) or re.fullmatch(r"(Ch|Su|AH|MN)\.[A-Za-z]{0,3}\.?\d+\.\d+", piece):
                ids.append(piece)
            elif piece:
                ids.append(piece)   # malformed ID - will be flagged as non-existent
    return ids


def _cos(a, b) -> float:
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    num = sum(a[k] * b[k] for k in keys)
    den = (sum(v * v for v in a.values()) ** 0.5) * (sum(v * v for v in b.values()) ** 0.5)
    return num / den if den else 0.0


# Deterministic contradiction guard (NLI-lite): Ayurvedic guna opposites + polarity words.
ANTONYMS = [
    ({"hot", "warm", "ushna", "heating"}, {"cold", "cool", "cooling", "shita", "sita"}),
    ({"heavy", "guru"}, {"light", "laghu"}),
    ({"dry", "ruksha", "rough"}, {"oily", "unctuous", "snigdha", "smooth"}),
    ({"sharp", "tikshna"}, {"dull", "mild", "soft", "mrdu"}),
    ({"noon", "afternoon", "late", "evening", "night"}, {"sunrise", "morning", "early", "brahma", "muhurta"}),
    ({"best", "good", "beneficial", "wholesome", "healthy", "safe", "excellent"}, {"unwholesome", "harmful", "ahita", "poison", "harm", "avoid", "avoided"}),
    ({"increase", "increases", "aggravate", "aggravates"}, {"decrease", "decreases", "pacify", "pacified", "pacifies"}),
    ({"everyone", "always", "daily", "any"}, {"individual", "examining", "proper", "properly", "quantity", "only"}),
]
NEGATIONS = {"not", "never", "no", "without", "nothing", "none", "cannot", "dont", "doesnt"}


def contradiction(sentence_toks: set[str], verse_toks: set[str]) -> str | None:
    s_neg = sentence_toks & NEGATIONS
    v_neg = verse_toks & NEGATIONS
    if s_neg and not v_neg:
        return f"negation '{next(iter(s_neg))}' not present in verse"
    for a, b in ANTONYMS:
        for x, y in ((a, b), (b, a)):
            if sentence_toks & x and not (verse_toks & x) and verse_toks & y:
                return f"'{next(iter(sentence_toks & x))}' contradicts verse ('{next(iter(verse_toks & y))}')"
    return None


class CitationVerifier:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.nli = None
        if os.environ.get("PRAMANA_NLI") == "1":
            try:
                from transformers import pipeline  # type: ignore
                self.nli = pipeline("text-classification",
                                    model=os.environ.get("PRAMANA_NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"))
            except Exception:  # pragma: no cover
                self.nli = None

    def _expand(self, toks: list[str]) -> set[str]:
        out = set(toks)
        for t in toks:
            tag = self.kb.surface_to_tag.get(t)
            if tag:
                out.add(tag)
        return out

    def support(self, sentence: str, vid: str) -> float:
        v = self.kb.get(vid)
        if not v:
            return 0.0
        clean = _ID_BRACKET.sub("", sentence)
        s_toks = [t for t in tokenize(clean) if len(t) > 2]
        if not s_toks:
            return 0.0
        v_text = v.en + " " + " ".join(v.tags) + " " + v.iast + " " + v.hi
        v_toks = self._expand(tokenize(v_text))
        s_exp = [t for t in s_toks]
        recall = sum(1 for t in s_exp if t in v_toks or self.kb.surface_to_tag.get(t) in v_toks
                     or any(t[:5] == w[:5] for w in v_toks if len(t) >= 5 and len(w) >= 5)) / len(s_exp)
        chars = _cos(char_ngrams(clean), char_ngrams(v.en))
        score = 0.7 * recall + 0.3 * min(chars / 0.5, 1.0)
        self._last_contra = contradiction(set(tokenize(clean)) | {w for w in re.findall(r"[a-z]+", clean.lower())},
                                          set(tokenize(v.en)) | {w for w in re.findall(r"[a-z]+", v.en.lower())})
        if self._last_contra:
            score = min(score, 0.1)
        if self.nli is not None:
            try:
                res = self.nli({"text": v.en, "text_pair": clean}, top_k=None)
                ent = next((r["score"] for r in res if r["label"].lower().startswith("entail")), 0.0)
                score = 0.5 * score + 0.5 * ent
            except Exception:
                pass
        return float(score)

    def verify(self, answer: str, allowed_ids: set[str] | None = None, lang: str = "en",
               trusted_source: bool = False, align_candidates: list[str] | None = None) -> VerificationReport:
        """trusted_source=True when the text was composed from verse-store rows (extractive)."""
        rep = VerificationReport()
        if trusted_source:
            stripped = answer.strip()
        elif lang == "hi":
            stripped = strip_sanskrit_like(answer)   # keep Hindi, drop shloka-like Devanagari
        else:
            stripped = strip_devanagari(answer)
        rep.devanagari_stripped = stripped != answer.strip()
        for sent in split_sentences(stripped):
            ids = extract_ids(sent)
            if not ids:
                # Attribution-by-retrieval: AyurParam often omits IDs. We attach the best-supporting
                # *retrieved* verse only if it passes the same support + contradiction checks.
                if align_candidates:
                    cand = {}
                    for i in align_candidates:
                        sc_i = self.support(sent, i)
                        if not getattr(self, "_last_contra", None):
                            cand[i] = sc_i
                    if cand:
                        best = max(cand, key=cand.get)
                        if cand[best] >= SUPPORT_THRESHOLD:
                            rep.sentences.append(SentenceCheck(sent.rstrip(" .") + f" [{best}].", [best], "verified",
                                                               round(cand[best], 3), "citation aligned by verifier (model gave no ID)", best))
                            continue
                rep.sentences.append(SentenceCheck(sent, [], "unverified", 0.0, "no citation"))
                continue
            bad = [i for i in ids if i not in self.kb.verses]
            good = [i for i in ids if i in self.kb.verses]
            if not good:
                rep.sentences.append(SentenceCheck(sent, ids, "removed", 0.0,
                                                   f"cited ID(s) not in verse store: {', '.join(bad)}"))
                continue
            scores, contra = {}, {}
            for i in good:
                scores[i] = self.support(sent, i)
                contra[i] = getattr(self, "_last_contra", None)
            best = max(scores, key=scores.get)
            sc = scores[best]
            reason = ""
            if bad:
                reason = f"dropped invalid ID(s): {', '.join(bad)}. "
            if allowed_ids is not None and best not in allowed_ids:
                reason += "cited verse was not in retrieved evidence. "
            status = "verified" if sc >= SUPPORT_THRESHOLD else "unverified"
            if status == "unverified":
                reason += f"contradiction: {contra[best]}" if contra.get(best) else f"support {sc:.2f} < {SUPPORT_THRESHOLD}"
            clean_sent = sent
            for b in bad:
                clean_sent = clean_sent.replace(b, "").replace("[]", "").replace("[, ", "[").replace(", ]", "]")
            rep.sentences.append(SentenceCheck(clean_sent, good, status, round(sc, 3), reason.strip(), best))
        return rep


def support_matrix(verifier: CitationVerifier, sentences: list[str], ids: list[str]) -> np.ndarray:
    return np.array([[verifier.support(s, i) for i in ids] for s in sentences])
