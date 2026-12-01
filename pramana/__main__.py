"""`python -m pramana [--port 8000]` - runs FastAPI if installed, else a zero-dependency server."""
from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

WEB = Path(__file__).resolve().parent.parent / "web"


def run_std(host: str, port: int) -> None:
    from . import api_core

    class H(BaseHTTPRequestHandler):
        def _send(self, obj, code=200, ctype="application/json"):
            data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if "json" in ctype or "html" in ctype else ""))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.end_headers()

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = u.path
            if p in ("/", "/index.html"):
                return self._send((WEB / "index.html").read_bytes(), ctype="text/html")
            if p.startswith("/static/"):
                f = WEB / p[len("/static/"):]
                if f.is_file():
                    ct = {"js": "application/javascript", "css": "text/css", "svg": "image/svg+xml", "png": "image/png"}.get(f.suffix[1:], "application/octet-stream")
                    return self._send(f.read_bytes(), ctype=ct)
            routes = {
                "/api/health": api_core.health, "/api/verses": api_core.verses, "/api/rules": api_core.rules,
                "/api/graph": api_core.graph, "/api/quiz": api_core.quiz, "/api/metrics": api_core.metrics,
                "/api/lineage": api_core.data_lineage,
            }
            if p in routes:
                return self._send(routes[p]())
            if p == "/api/search":
                return self._send(api_core.search(q.get("q", ""), int(q.get("k", 8))))
            if p.startswith("/api/verse/"):
                return self._send(api_core.verse(unquote(p.split("/api/verse/")[1])))
            if p.startswith("/api/dravya/"):
                return self._send(api_core.dravya(unquote(p.split("/api/dravya/")[1])))
            self._send({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            p = urlparse(self.path).path
            routes = {"/api/ask": api_core.ask, "/api/fhir": api_core.fhir, "/api/feedback": api_core.feedback,
                      "/api/generate": api_core.generate}
            if p in routes:
                try:
                    return self._send(routes[p](body))
                except Exception as e:  # pragma: no cover
                    return self._send({"error": str(e)}, 500)
            self._send({"error": "not found"}, 404)

        def log_message(self, *a):
            pass

    print(f"Pramana-Ayur (std server) on http://{host}:{port}")
    ThreadingHTTPServer((host, port), H).serve_forever()


def _safe(fn):
    try:
        fn()
        print("AyurParam loaded.")
    except Exception as e:  # pragma: no cover
        print("AyurParam preload failed:", e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--std", action="store_true", help="force the zero-dependency server")
    a = ap.parse_args()
    from .pipeline import get_pipeline
    p = get_pipeline()
    print(f"Generator: {p.generator.name} | verses: {len(p.kb.verses)} | rules: {len(p.kb.rules)}")
    if hasattr(p.generator, "_load"):  # pre-load AyurParam in the background so the first answer is fast
        import threading
        threading.Thread(target=lambda: _safe(p.generator._load), daemon=True).start()
    if not a.std:
        try:
            import uvicorn  # type: ignore
            print(f"Pramana-Ayur (FastAPI) on http://{a.host}:{a.port}  - docs at /docs")
            uvicorn.run("pramana.server:app", host=a.host, port=a.port)
            return
        except ImportError:
            pass
    run_std(a.host, a.port)


if __name__ == "__main__":
    main()
