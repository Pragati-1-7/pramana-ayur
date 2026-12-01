"""Hybrid retriever: BM25 (word) + char-n-gram TF-IDF (robust to sandhi / IAST / spelling)
+ tag/graph boost, fused with Reciprocal Rank Fusion, with a calibrated abstention gate.

Pure-python + numpy so it runs on any laptop CPU. A dense BGE-M3 index can be plugged in
via `DenseIndex` when sentence-transformers is installed (PRAMANA_DENSE=1).
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .store import KnowledgeBase, Verse
from .translit import ascii_fold, devanagari_to_iast, has_devanagari

STOP = set("""a an the of and or to in on for is are was be by with as at from that this it its
what which who how why when does do can should i me my we our you your about into than then
there their them they he she his her not no any all also more most very per kya hai ka ki ke
me se ko aur""".split())


def tokenize(text: str) -> list[str]:
    t = ascii_fold(text)
    toks = re.findall(r"[a-z0-9]+|[ऀ-ॿ]+", t)
    return [x for x in toks if x not in STOP and len(x) > 1]


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> Counter:
    t = " " + re.sub(r"\s+", " ", ascii_fold(text)) + " "
    c: Counter = Counter()
    for n in range(n_min, n_max + 1):
        for i in range(len(t) - n + 1):
            g = t[i:i + n]
            if g.strip():
                c[g] += 1
    return c


GENERIC_TAGS = {"definition", "safety", "disease", "chikitsa", "svastha", "mind"}


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.N, 1)
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {w: math.log(1 + (self.N - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, q: list[str]) -> np.ndarray:
        out = np.zeros(self.N)
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


class CharTfidf:
    def __init__(self, texts: list[str]):
        self.vocab: dict[str, int] = {}
        rows = []
        for t in texts:
            c = char_ngrams(t)
            rows.append(c)
            for g in c:
                self.vocab.setdefault(g, len(self.vocab))
        df = np.zeros(len(self.vocab))
        for c in rows:
            for g in c:
                df[self.vocab[g]] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1
        self.mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, c in enumerate(rows):
            for g, f in c.items():
                self.mat[i, self.vocab[g]] = (1 + math.log(f)) * self.idf[self.vocab[g]]
        norms = np.linalg.norm(self.mat, axis=1, keepdims=True) + 1e-9
        self.mat /= norms

    def scores(self, q: str) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for g, f in char_ngrams(q).items():
            j = self.vocab.get(g)
            if j is not None:
                v[j] = (1 + math.log(f)) * self.idf[j]
        n = np.linalg.norm(v)
        if n == 0:
            return np.zeros(self.mat.shape[0])
        return self.mat @ (v / n)


class DenseIndex:
    """Optional multilingual dense index (BGE-M3). Enabled with PRAMANA_DENSE=1."""

    def __init__(self, texts: list[str]):
        from sentence_transformers import SentenceTransformer  # type: ignore
        self.model = SentenceTransformer(os.environ.get("PRAMANA_EMBED", "BAAI/bge-m3"))
        self.mat = self.model.encode(texts, normalize_embeddings=True)

    def scores(self, q: str) -> np.ndarray:
        v = self.model.encode([q], normalize_embeddings=True)[0]
        return self.mat @ v


@dataclass
class Hit:
    verse: Verse
    score: float          # fused, normalised 0..1
    bm25: float
    char: float
    tag: float
    rank: int

    def to_dict(self) -> dict:
        return {"id": self.verse.id, "score": round(self.score, 3), "bm25": round(self.bm25, 3),
                "char": round(self.char, 3), "tag": round(self.tag, 3), "rank": self.rank}


class HybridRetriever:
    RRF_K = 20

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.ids = list(kb.verses.keys())
        texts = [kb.verses[i].search_text for i in self.ids]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.char = CharTfidf(texts)
        self.dense = None
        if os.environ.get("PRAMANA_DENSE") == "1":
            try:
                self.dense = DenseIndex(texts)
            except Exception:  # pragma: no cover
                self.dense = None
        self.tau = float(os.environ.get("PRAMANA_TAU", "0.30"))

    def search(self, query: str, k: int = 5, extra_tags: list[str] | None = None) -> tuple[list[Hit], dict]:
        q = query
        if has_devanagari(q):
            q = q + " " + devanagari_to_iast(q)
        tags, expansion = self.kb.expand_query(query)
        tags = list(dict.fromkeys(tags + (extra_tags or [])))
        q_exp = q + " " + " ".join(expansion)
        b = self.bm25.scores(tokenize(q_exp))
        c = self.char.scores(q_exp)
        t = np.array([len(set(tags) & set(self.kb.verses[i].tags)) for i in self.ids], dtype=float)
        rankings = [b, c, t]
        if self.dense is not None:
            rankings.append(self.dense.scores(q))
        fused = np.zeros(len(self.ids))
        for arr in rankings:
            order = np.argsort(-arr)
            for r, idx in enumerate(order):
                if arr[idx] > 0:
                    fused[idx] += 1.0 / (self.RRF_K + r + 1)
        max_possible = len(rankings) / (self.RRF_K + 1)
        # Evidence strength (for abstention): fused rank agreement x absolute lexical support
        b_norm = b / (b.max() + 1e-9) if b.max() > 0 else b
        strength = 0.5 * (fused / max_possible) + 0.25 * np.minimum(c / 0.35, 1.0) + 0.25 * np.minimum(t / 2.0, 1.0)
        order = np.argsort(-strength)[:k]
        hits = [Hit(self.kb.verses[self.ids[i]], float(strength[i]), float(b_norm[i]), float(c[i]), float(t[i]), r + 1)
                for r, i in enumerate(order) if strength[i] > 0]
        top = hits[0].score if hits else 0.0
        # Domain-coverage check: share of query content words known to the corpus vocabulary.
        q_toks = [w for w in tokenize(q) if not w.isdigit()]
        known = [w for w in q_toks if w in self.bm25.idf]
        coverage = len(known) / max(len(q_toks), 1)
        domain_tags = [x for x in tags if x not in GENERIC_TAGS]
        off_domain = not domain_tags and coverage < 0.6 and (c.max() if len(c) else 0) < 0.35
        abstain = top < self.tau or off_domain
        meta = {"tags": tags, "expansion": expansion[:12], "top_score": round(top, 3), "tau": self.tau,
                "coverage": round(coverage, 2), "off_domain": bool(off_domain),
                "abstain": bool(abstain), "dense": self.dense is not None}
        return hits, meta
