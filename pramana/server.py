"""FastAPI gateway. Run:  uvicorn pramana.server:app --port 8000   (or: python -m pramana)"""
from __future__ import annotations

from pathlib import Path

from fastapi import Body, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, api_core

WEB = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="Pramana-Ayur API", version=__version__,
              description="Source-grounded, safety-first Ayurveda co-pilot built on AyurParam.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return api_core.health()


@app.post("/api/ask")
def ask(body: dict = Body(...)):
    return api_core.ask(body)


@app.get("/api/verse/{vid}")
def verse(vid: str):
    return api_core.verse(vid)


@app.get("/api/verses")
def verses():
    return api_core.verses()


@app.get("/api/search")
def search(q: str, k: int = 8):
    return api_core.search(q, k)


@app.get("/api/rules")
def rules():
    return api_core.rules()


@app.get("/api/graph")
def graph():
    return api_core.graph()


@app.get("/api/dravya/{key}")
def dravya(key: str):
    return api_core.dravya(key)


@app.post("/api/fhir")
def fhir(body: dict = Body(...)):
    return JSONResponse(api_core.fhir(body), media_type="application/fhir+json")


@app.get("/api/quiz")
def quiz():
    return api_core.quiz()


@app.post("/api/generate")
def generate(body: dict = Body(...)):
    return api_core.generate(body)


@app.get("/api/metrics")
def metrics():
    return api_core.metrics()


@app.get("/api/lineage")
def lineage():
    return api_core.data_lineage()


@app.post("/api/feedback")
def feedback(body: dict = Body(...)):
    return api_core.feedback(body)


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB), name="static")
