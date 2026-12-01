"""Deterministic IAST <-> Devanagari transliteration (no external deps).

Used so that Devanagari shown to users is *derived* from the verified IAST row
in the verse store, never produced by the language model ("quote, don't generate").
"""
from __future__ import annotations

import re
import unicodedata

_VOWELS = [
    ("ai", "ऐ", "ै"), ("au", "औ", "ौ"),
    ("ā", "आ", "ा"), ("ī", "ई", "ी"), ("ū", "ऊ", "ू"),
    ("ṝ", "ॠ", "ॄ"), ("ṛ", "ऋ", "ृ"), ("ḹ", "ॡ", "ॣ"), ("ḷ", "ऌ", "ॢ"),
    ("a", "अ", ""), ("i", "इ", "ि"), ("u", "उ", "ु"), ("e", "ए", "े"), ("o", "ओ", "ो"),
]
_CONS = [
    ("kh", "ख"), ("gh", "घ"), ("ch", "छ"), ("jh", "झ"), ("ṭh", "ठ"), ("ḍh", "ढ"),
    ("th", "थ"), ("dh", "ध"), ("ph", "फ"), ("bh", "भ"),
    ("k", "क"), ("g", "ग"), ("ṅ", "ङ"), ("c", "च"), ("j", "ज"), ("ñ", "ञ"),
    ("ṭ", "ट"), ("ḍ", "ड"), ("ṇ", "ण"), ("t", "त"), ("d", "द"), ("n", "न"),
    ("p", "प"), ("b", "ब"), ("m", "म"), ("y", "य"), ("r", "र"), ("l", "ल"),
    ("v", "व"), ("ś", "श"), ("ṣ", "ष"), ("s", "स"), ("h", "ह"),
]
_OTHER = [("ṃ", "ं"), ("ṁ", "ं"), ("ḥ", "ः"), ("'", "ऽ"), ("’", "ऽ"), ("||", "॥"), ("|", "।")]
_VIRAMA = "्"


def iast_to_devanagari(text: str) -> str:
    s = unicodedata.normalize("NFC", text.lower())
    out: list[str] = []
    i = 0
    prev_cons = False
    while i < len(s):
        matched = False
        for lat, dev in _CONS:
            if s.startswith(lat, i):
                if prev_cons:
                    out.append(_VIRAMA)
                out.append(dev)
                prev_cons = True
                i += len(lat)
                matched = True
                break
        if matched:
            continue
        for lat, ind, mat in _VOWELS:
            if s.startswith(lat, i):
                out.append(mat if prev_cons else ind)
                prev_cons = False
                i += len(lat)
                matched = True
                break
        if matched:
            continue
        for lat, dev in _OTHER:
            if s.startswith(lat, i):
                if prev_cons and lat not in ("ṃ", "ṁ", "ḥ"):
                    out.append(_VIRAMA)
                out.append(dev)
                prev_cons = False
                i += len(lat)
                matched = True
                break
        if matched:
            continue
        ch = s[i]
        if prev_cons:
            out.append(_VIRAMA)
        out.append(ch)
        prev_cons = False
        i += 1
    if prev_cons:
        out.append(_VIRAMA)
    return "".join(out)


# ---- Devanagari -> IAST (for Sanskrit queries typed in Devanagari) ----
_D_IND = {ind: lat for lat, ind, _ in _VOWELS}
_D_MAT = {mat: lat for lat, _, mat in _VOWELS if mat}
_D_CONS = {dev: lat for lat, dev in _CONS}
_D_OTHER = {"ं": "ṃ", "ः": "ḥ", "ऽ": "'", "।": "|", "॥": "||", "ँ": "ṃ"}


def devanagari_to_iast(text: str) -> str:
    out: list[str] = []
    pending_a = False
    for ch in unicodedata.normalize("NFC", text):
        if ch in _D_CONS:
            if pending_a:
                out.append("a")
            out.append(_D_CONS[ch])
            pending_a = True
        elif ch in _D_MAT:
            out.append(_D_MAT[ch])
            pending_a = False
        elif ch == _VIRAMA:
            pending_a = False
        elif ch in _D_IND:
            if pending_a:
                out.append("a")
            out.append(_D_IND[ch])
            pending_a = False
        elif ch in _D_OTHER:
            if pending_a:
                out.append("a")
            out.append(_D_OTHER[ch])
            pending_a = False
        else:
            if pending_a:
                out.append("a")
            out.append(ch)
            pending_a = False
    if pending_a:
        out.append("a")
    return "".join(out)


_DEVA_RE = re.compile(r"[ऀ-ॿ]")


def has_devanagari(text: str) -> bool:
    return bool(_DEVA_RE.search(text))


def ascii_fold(text: str) -> str:
    """IAST -> plain ASCII ('doṣa' -> 'dosa', 'śīta' -> 'sita') for lexical matching."""
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return t.replace("ṃ", "m").replace("ḥ", "h")


def strip_devanagari(text: str) -> str:
    """Safety layer L3: remove any model-written Devanagari."""
    return re.sub(r"[ऀ-ॿ]+[ऀ-ॿ\s।॥]*", "", text).strip()
