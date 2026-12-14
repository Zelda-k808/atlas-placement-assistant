"""Local chat UI for the Atlas Placement & Internship Cell assistant.

Run from the project root:

    .venv/bin/python webapp.py

Then open http://127.0.0.1:8765
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from run import answer_query, _get_assistant

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "web" / "index.html"
HOST = "127.0.0.1"
PORT = 8765
_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            if not INDEX.is_file():
                self._json({"error": "web/index.html is missing."}, 500)
                return
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/health":
            assistant = _get_assistant()
            self._json({
                "ok": True,
                "provider": assistant.llm.provider,
                "model": assistant.llm.ollama_model,
            })
            return
        self._json({"error": "Not found."}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/chat":
            self._json({"error": "Not found."}, 404)
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._json({"error": "Request body must be JSON."}, 400)
            return
        query = str(body.get("query", "")).strip()
        if not query:
            self._json({"error": "Type a question first."}, 400)
            return
        if len(query) > 4000:
            self._json({"error": "Keep the question under 4000 characters."}, 400)
            return
        if not _LOCK.acquire(blocking=False):
            self._json({
                "error": "The assistant is still answering the previous question. Wait for that reply, then try again.",
            }, 409)
            return
        try:
            result = answer_query(query)
        except Exception as exc:
            self._json({"error": f"The assistant failed: {exc}"}, 500)
            return
        finally:
            _LOCK.release()
        self._json(result)


def main() -> None:
    print("Loading the placement assistant (first request also warms the model)...")
    _get_assistant()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Atlas Placement Cell is running at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
