"""Knowledge layer: verse store, lexicon, dravya graph, samprapti templates, rule base.

Everything is loaded from versioned YAML/JSONL in data/ so the clinical team can
edit content without touching code.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .translit import ascii_fold, iast_to_devanagari

DATA_DIR = Path(os.environ.get("PRAMANA_DATA", Path(__file__).resolve().parent.parent / "data"))

TEXT_NAMES = {
    "Ch": "Charaka Samhita", "Su": "Sushruta Samhita", "AH": "Ashtanga Hridaya",
    "MN": "Madhava Nidana",
}
STHANA_NAMES = {
    "Su": "Sutrasthana", "Sha": "Sharirasthana", "Ci": "Chikitsasthana", "Ni": "Nidanasthana",
    "Vi": "Vimanasthana", "In": "Indriyasthana", "Ka": "Kalpasthana", "Si": "Siddhisthana",
    "Ut": "Uttaratantra",
}
VERSE_ID_RE = re.compile(r"\b(Ch|Su|AH|AS|MN|BP)\.(?:[A-Z][a-z]{1,2}\.)?\d+\.\d+(?:-\d+)?\b")


@dataclass
class Verse:
    id: str
    iast: str
    en: str
    hi: str = ""
    tags: list[str] = field(default_factory=list)
    devanagari: str = ""
    text_name: str = ""
    sthana: str = ""
    adhyaya: str = ""
    shloka: str = ""
    review_status: str = "pending_bams_review"
    edition_note: str = ""
    commentary: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @property
    def search_text(self) -> str:
        return " ".join([self.en, self.hi, ascii_fold(self.iast), " ".join(self.tags), self.id])


def _parse_id(vid: str) -> tuple[str, str, str, str]:
    parts = vid.split(".")
    text = TEXT_NAMES.get(parts[0], parts[0])
    if len(parts) == 4:
        return text, STHANA_NAMES.get(parts[1], parts[1]), parts[2], parts[3]
    if len(parts) == 3:
        return text, "", parts[1], parts[2]
    return text, "", "", ""


class KnowledgeBase:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.verses: dict[str, Verse] = {}
        self._load_verses()
        self.lexicon = self._yaml("lexicon.yaml")
        self.dravyas: dict = self._yaml("dravya.yaml").get("dravyas", {})
        self.samprapti: dict = self._yaml("samprapti.yaml").get("diseases", {})
        rules = self._yaml("rules/safety_rules.yaml")
        self.rules: list[dict] = rules.get("rules", [])
        self.rules_version: str = rules.get("version", "0")
        self.anupana: dict = rules.get("anupana", {})
        # reverse synonym map: surface form -> canonical tag
        self.surface_to_tag: dict[str, str] = {}
        for tag, forms in (self.lexicon.get("synonyms") or {}).items():
            self.surface_to_tag[tag.lower()] = tag
            for f in forms:
                self.surface_to_tag[f.lower()] = tag

    def _yaml(self, rel: str) -> dict:
        p = self.data_dir / rel
        if not p.exists():
            return {}
        with open(p, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def _add_verse(self, row: dict, default_text_name: str = "") -> None:
        vid = row["id"].strip()
        text, sthana, adh, shl = _parse_id(vid)
        v = Verse(
            id=vid, iast=row.get("iast", "").strip(), en=row.get("en", "").strip(),
            hi=row.get("hi", "").strip(), tags=[t.lower() for t in row.get("tags", [])],
            text_name=row.get("text_name", text or default_text_name), sthana=sthana,
            adhyaya=adh, shloka=shl, review_status=row.get("review_status", "pending_bams_review"),
            edition_note=row.get("edition_note", ""), commentary=row.get("commentary", []) or [],
        )
        # Quote, don't generate: Devanagari is always derived from the stored IAST row.
        v.devanagari = row.get("devanagari") or iast_to_devanagari(v.iast)
        self.verses[vid] = v

    def _load_verses(self) -> None:
        y = self._yaml("verses.yaml")
        for row in y.get("verses", []):
            self._add_verse(row)
        # Optional bulk corpus produced by scripts/ingest_corpus.py
        extra = self.data_dir / "corpus" / "verses.jsonl"
        if extra.exists():
            with open(extra, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        self._add_verse(json.loads(line))

    # ---------------------------------------------------------------- helpers
    def get(self, vid: str) -> Verse | None:
        return self.verses.get(vid)

    def expand_query(self, q: str) -> tuple[list[str], list[str]]:
        """Return (canonical tags hit, expansion terms) for a query (G4: vocabulary bridge)."""
        ql = q.lower()
        tags: list[str] = []
        for surface, tag in sorted(self.surface_to_tag.items(), key=lambda x: -len(x[0])):
            if surface and _contains(ql, surface) and tag not in tags:
                tags.append(tag)
        expansion = []
        for t in tags:
            expansion.append(t)
            expansion.extend((self.lexicon.get("synonyms") or {}).get(t, [])[:4])
        return tags, expansion

    def find_dravyas(self, text: str) -> list[str]:
        tl = ascii_fold(text)
        found = []
        for key, d in self.dravyas.items():
            names = [key.replace("_", " ")] + [str(n) for n in (d.get("names") or {}).values()]
            for n in names:
                n_f = ascii_fold(n)
                if n_f and (n_f in tl or n.lower() in text.lower()):
                    found.append(key)
                    break
        return found


def _contains(text: str, needle: str) -> bool:
    if re.search(r"[ऀ-ॿ]", needle):
        return needle in text
    return re.search(r"(?<![a-z])" + re.escape(needle) + r"(?![a-z])", text) is not None


@lru_cache(maxsize=1)
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()
