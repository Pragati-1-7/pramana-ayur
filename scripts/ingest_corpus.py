"""Ingest a larger verse corpus into data/corpus/verses.jsonl.

Input: CSV or JSONL with columns  id, iast | devanagari, en, hi (optional), tags (optional, ';'-separated),
       edition (optional), source_url (optional), licence (optional)

  python scripts/ingest_corpus.py my_charaka.csv --text "Charaka Samhita" --licence "public domain"

Steps (data lineage is written to data/corpus/LINEAGE.jsonl):
  1. Unicode NFC normalisation
  2. Devanagari -> IAST if only Devanagari is given (IAST stays canonical)
  3. Verse-ID validation against the  Text.Sthana.Adhyaya.Shloka  scheme
  4. de-duplication by ID; every row lands as review_status=pending_bams_review
Text that cannot be redistributed should be ingested locally and NOT committed (data/corpus/raw is git-ignored).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pramana.translit import devanagari_to_iast  # noqa: E402

ID_RE = re.compile(r"^(Ch|Su|AH|AS|MN|BP)\.([A-Z][a-z]{1,2}\.)?\d+\.\d+(-\d+)?$")


def rows(path: Path):
    if path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
    else:
        with open(path, encoding="utf-8-sig") as fh:
            yield from csv.DictReader(fh)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--text", default="")
    ap.add_argument("--licence", default="unknown")
    ap.add_argument("--edition", default="")
    a = ap.parse_args()
    out_dir = ROOT / "data" / "corpus"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "verses.jsonl"
    existing = set()
    if out.exists():
        existing = {json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines() if x.strip()}
    n_ok = n_bad = n_dup = 0
    with open(out, "a", encoding="utf-8") as fh:
        for r in rows(a.src):
            vid = (r.get("id") or "").strip()
            if not ID_RE.match(vid):
                n_bad += 1
                continue
            if vid in existing:
                n_dup += 1
                continue
            iast = unicodedata.normalize("NFC", (r.get("iast") or "").strip())
            if not iast and r.get("devanagari"):
                iast = devanagari_to_iast(r["devanagari"])
            tags = r.get("tags") or []
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(";") if t.strip()]
            fh.write(json.dumps({"id": vid, "iast": iast, "en": (r.get("en") or "").strip(), "hi": (r.get("hi") or "").strip(),
                                 "tags": tags, "text_name": a.text or None, "review_status": "pending_bams_review",
                                 "edition_note": r.get("edition") or a.edition}, ensure_ascii=False) + "\n")
            existing.add(vid)
            n_ok += 1
    sha = hashlib.sha256(a.src.read_bytes()).hexdigest()[:16]
    with open(out_dir / "LINEAGE.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": dt.datetime.now().isoformat(), "file": a.src.name, "sha256_16": sha, "text": a.text,
                             "licence": a.licence, "edition": a.edition, "ingested": n_ok, "rejected_bad_id": n_bad,
                             "duplicates": n_dup}) + "\n")
    print(f"ingested {n_ok}, rejected {n_bad} (bad id), {n_dup} duplicates -> {out}")


if __name__ == "__main__":
    main()
