"""
Local HTTP server for the brain viewer, standard library only.

It binds to 127.0.0.1. Every /api/ call must carry the random per-launch
token that is written into the served page, and the Host header must be
local. Together these stop other web pages, which cannot read our page, from
driving the server. Opening a checkpoint unpickles it, so that matters.
"""

import json
import mimetypes
import os
import secrets
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..checkpoint import _sidecar_path
from . import scene as S
from .session import Session

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
SKIP_DIRS = {".git", "__pycache__", "node_modules", "vendor", ".cache", ".idea", ".vscode"}
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
         ".html": "text/html; charset=utf-8", ".json": "application/json",
         ".png": "image/png", ".svg": "image/svg+xml", ".txt": "text/plain"}


def _is_dsna_pt(path):
    try:
        with open(_sidecar_path(path), encoding="utf-8") as fh:
            return json.load(fh).get("format") == "dsna-1"
    except (OSError, ValueError):
        return False


def find_files(roots, max_depth=4, limit=300):
    out, seen = [], set()
    for root in roots:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip(os.sep).count(os.sep)
        for d, dirs, files in os.walk(root):
            if d.count(os.sep) - base_depth >= max_depth:
                dirs[:] = []
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
            for f in files:
                p = os.path.join(d, f)
                ext = os.path.splitext(f)[1].lower()
                if p in seen or f.endswith(".tmp.npz"):
                    continue
                if ext == ".npz" or (ext == ".pt" and _is_dsna_pt(p)):
                    seen.add(p)
                    st = os.stat(p)
                    out.append({"path": p, "name": f, "dir": d, "kind":
                                "checkpoint" if ext == ".pt" else
                                ("live" if f.endswith("_live.npz") else "snapshot"),
                                "mtime": st.st_mtime, "bytes": st.st_size})
                    if len(out) >= limit:
                        return sorted(out, key=lambda r: -r["mtime"])
    return sorted(out, key=lambda r: -r["mtime"])


class State:
    def __init__(self, roots):
        self.roots = list(roots)
        self.lock = threading.Lock()
        self.src = self.scene = self.session = None
        self.mtime = None

    def open(self, path, keep_layout=False):
        path = os.path.abspath(os.path.expanduser(path.strip().strip('"')))
        if not os.path.exists(path):
            if path.lower().endswith(".npz"):
                return {"waiting": True, "path": path}
            raise FileNotFoundError(f"no such file: {path}")
        with self.lock:
            src = S.load_source(path)
            if not (keep_layout and self.scene is not None and self.scene.n == src.n):
                self.scene = S.Scene(src)
            else:
                self.scene.refresh(src)
            self.src = src
            self.session = Session(src) if src.model is not None else None
            self.mtime = os.stat(path).st_mtime_ns
            d = os.path.dirname(path)
            if d not in self.roots:
                self.roots.append(d)
            return self.scene.payload(src)

    def poll(self):
        with self.lock:
            if self.src is None:
                return {"changed": False}
            path = self.src.path
            try:
                m = os.stat(path).st_mtime_ns
            except OSError:
                return {"changed": False}
            if m == self.mtime:
                return {"changed": False}
            if self.src.mode == "checkpoint":
                self.mtime = m
                return {"changed": False, "stale": True}
        try:
            payload = self.open(path, keep_layout=True)
        except (OSError, ValueError, KeyError, EOFError):
            return {"changed": False}          # mid-write: next poll
        payload["changed"] = True
        return payload

    def regroup(self):
        with self.lock:
            if self.src is None:
                raise ValueError("nothing open")
            self.scene = S.Scene(self.src, seed=int(time.time()) % 1000)
            return self.scene.payload(self.src)


def make_handler(state, token):
    class H(BaseHTTPRequestHandler):
        server_version = "dsna-brain"

        def log_message(self, fmt, *args):     # quiet console
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, default=float, separators=(",", ":")).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _host_ok(self):
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost", "[::1]")

        def _api_ok(self):
            return self._host_ok() and secrets.compare_digest(
                self.headers.get("X-Brain-Token", ""), token)

        def do_GET(self):
            if not self._host_ok():
                return self._send(403, {"error": "forbidden"})
            url = urllib.parse.urlparse(self.path)
            if url.path in ("/", "/index.html"):
                with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as fh:
                    html = fh.read().replace("__BRAIN_TOKEN__", token)
                return self._send(200, html, TYPES[".html"])
            if url.path.startswith("/static/"):
                rel = urllib.parse.unquote(url.path[len("/static/"):])
                full = os.path.abspath(os.path.join(STATIC, rel))
                if not full.startswith(STATIC + os.sep) or not os.path.isfile(full):
                    return self._send(404, {"error": "not found"})
                ext = os.path.splitext(full)[1].lower()
                with open(full, "rb") as fh:
                    return self._send(200, fh.read(), TYPES.get(
                        ext, mimetypes.guess_type(full)[0] or "application/octet-stream"))
            if not url.path.startswith("/api/"):
                return self._send(404, {"error": "not found"})
            if not self._api_ok():
                return self._send(403, {"error": "forbidden"})
            try:
                if url.path == "/api/files":
                    return self._send(200, {"files": find_files(state.roots),
                                            "roots": state.roots})
                if url.path == "/api/poll":
                    return self._send(200, state.poll())
            except Exception as exc:
                return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._api_ok():
                return self._send(403, {"error": "forbidden"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                p = urllib.parse.urlparse(self.path).path
                if p == "/api/open":
                    return self._send(200, state.open(body.get("path", ""),
                                                      bool(body.get("keep_layout"))))
                if p == "/api/present":
                    if state.session is None:
                        raise ValueError("this file is view-only; open a checkpoint (.pt) "
                                         "to send inputs")
                    return self._send(200, state.session.present(body.get("x", [])))
                if p == "/api/regroup":
                    return self._send(200, state.regroup())
            except Exception as exc:
                return self._send(400, {"error": f"{type(exc).__name__}: {exc}"})
            return self._send(404, {"error": "not found"})
    return H


def serve(roots, port=0):
    """Returns (server, url, token); call server.serve_forever()."""
    token = secrets.token_urlsafe(18)
    state = State(roots)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state, token))
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    return srv, url, token
