"""Local console for the navigation simulation.

Start::

    python scripts/serve_ui.py

Then open the printed URL. The page plays, pauses, steps, and drives the
same EKF / LiDAR / A* / DWA stack as ``run_simulation``.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_slam.live import LiveSimulation

PAGE = ROOT / "web" / "index.html"
SESSION = LiveSimulation()
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        line = fmt % args
        if "/api/step" in line:
            return
        print(line)

    def _send(self, code, body, content_type):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, payload):
        self._send(code, json.dumps(payload), "application/json; charset=utf-8")

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            if not PAGE.is_file():
                self._json(500, {"error": "web/index.html is missing"})
                return
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/state":
            with LOCK:
                self._json(200, SESSION.payload())
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json()
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid json"})
            return
        global SESSION
        try:
            with LOCK:
                if path == "/api/reset":
                    goal = body.get("goal")
                    SESSION = LiveSimulation(
                        seed=int(body.get("seed", 7)),
                        use_ekf=bool(body.get("use_ekf", True)),
                        goal=goal,
                        mode=body.get("mode", "auto"),
                    )
                    self._json(200, SESSION.payload())
                    return
                if path == "/api/config":
                    SESSION.configure(use_ekf=body.get("use_ekf"), mode=body.get("mode"))
                    self._json(200, SESSION.frame())
                    return
                if path == "/api/goal":
                    SESSION.set_goal(body["x"], body["y"])
                    self._json(200, SESSION.frame())
                    return
                if path == "/api/step":
                    self._json(200, SESSION.step(body.get("command")))
                    return
        except (KeyError, TypeError, ValueError) as exc:
            self._json(400, {"error": str(exc)})
            return
        self._json(404, {"error": "not found"})


def main():
    parser = argparse.ArgumentParser(description="Serve the navigation console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Navigation console: {url}", flush=True)
    print("Stop with Ctrl+C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
