"""Lightweight local Web UI server for the Atlas Placement & Internship Cell Assistant.
Run: python server.py [--port 8000]
"""
import argparse
import importlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import tools_stub
from agent import BACKEND_TOOLS, PlacementAssistant

ROOT = Path(__file__).resolve().parent
WEB_INDEX = ROOT / "web" / "index.html"

_LOCK = threading.Lock()
_ASSISTANT = PlacementAssistant()


def _model_info() -> dict:
    llm = _ASSISTANT.llm
    if llm.provider == "ollama":
        model = llm.ollama_model
    elif llm.provider == "openai":
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    elif llm.provider == "gemini":
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    elif llm.provider == "groq":
        model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    else:
        model = llm.provider
    return {"provider": llm.provider, "model": model}


class AssistantHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, payload: object, status: int = 200) -> None:
        raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str, status: int = 200) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            if not WEB_INDEX.exists():
                self._send_json({"error": "web/index.html not found"}, status=404)
                return
            self._send_html(WEB_INDEX.read_text(encoding="utf-8"))
            return

        if parsed.path == "/api/health":
            info = _model_info()
            self._send_json({"ok": True, **info})
            return

        if parsed.path == "/api/meta":
            docs = []
            for d in _ASSISTANT.retriever.list_docs():
                full = _ASSISTANT.retriever.read_doc(d["file"])
                docs.append({
                    "file": d["file"],
                    "title": d["title"],
                    "content": full.get("content", ""),
                })
            students = getattr(tools_stub, "_STUDENTS", {})
            drives = getattr(tools_stub, "_DRIVES", {})
            tickets = getattr(tools_stub, "_TICKETS", {})
            self._send_json({
                **_model_info(),
                "docs": docs,
                "tools": sorted(BACKEND_TOOLS),
                "sample_ids": {
                    "students": list(students.keys()),
                    "drives": list(drives.keys()),
                    "tickets": list(tickets.keys()),
                },
            })
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(body.decode("utf-8")) if body else {}
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return

        if parsed.path in {"/api/chat", "/api/query"}:
            query = str(data.get("query", "")).strip()
            if not query:
                self._send_json({"error": "Query cannot be empty."}, status=400)
                return
            with _LOCK:
                result = _ASSISTANT.answer_query(query)
            self._send_json(result)
            return

        if parsed.path == "/api/reset":
            with _LOCK:
                importlib.reload(tools_stub)
            self._send_json({"reset": True, "message": "Session state reset."})
            return

        self._send_json({"error": "Not found"}, status=404)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Atlas Placement Assistant Web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    info = _model_info()
    server = ThreadingHTTPServer((args.host, args.port), AssistantHandler)
    print(f"Atlas Placement Assistant Web UI running at http://{args.host}:{args.port} ({info['provider']} • {info['model']})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
