#!/usr/bin/env python3
"""Local viewer server: Range-capable static files + Clip Studio annotations API.

Serves the repository root on a loopback address only (default 127.0.0.1:8778).

* ``GET``/``HEAD`` any file under the repo, with HTTP ``Range`` support
  (``206 Partial Content`` / ``416``), so long match MP4s can be seeked and
  jumped through quickly.  Dot-paths (``.git``, ``.venv`` ...) and anything that
  resolves outside the repo (``..``, symlinks) are refused.
* ``--work DIR`` serves ``/work/...`` from DIR instead of ``<repo>/work`` (e.g. a file-server
  share mounted at ``/Volumes/badminton/work``), so the match videos and Stage 4 outputs need
  not be on the Mac. Annotations then live in ``DIR/clip_studio/``.
* ``GET  /api/annotations`` -> ``work/clip_studio/annotations.json`` (or an empty document)
* ``POST /api/annotations`` <- JSON body, validated, written atomically.
  This is the only write the server ever does, and the target must live under
  ``work/clip_studio/``.  Requests must be ``application/json`` from the same
  origin (Host / Origin checked) so other web pages cannot write to it.

Usage::

    python3 scripts/serve_viewer.py                 # http://127.0.0.1:8778/sim/viewer/clip_studio.html
    python3 scripts/serve_viewer.py --port 8790
    python3 scripts/serve_viewer.py --work /Volumes/badminton/work   # data on a mounted SMB share
    python3 scripts/serve_viewer.py --self-test
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import math
import os
import posixpath
import re
import shutil
import sys
import tempfile
import threading
import urllib.parse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORT = 8778
ANNOT_SCHEMA = "clip-annotations-v1"
MAX_BODY = 10 * 1024 * 1024
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
EXTRA_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
               ".json": "application/json", ".jsonl": "application/x-ndjson", ".mjs": "text/javascript",
               ".js": "text/javascript", ".wasm": "application/wasm", ".ply": "application/octet-stream",
               ".bin": "application/octet-stream", ".spz": "application/octet-stream"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def empty_annotations() -> dict:
    return {"schema_version": ANNOT_SCHEMA, "updated_at": None, "clips": {}, "manual_clips": [], "reviewed": {}}


def _rel_ok(p) -> bool:
    return (isinstance(p, str) and 0 < len(p) <= 512 and not p.startswith("/") and "\\" not in p
            and ".." not in p.split("/") and not any(part.startswith(".") for part in p.split("/")))


def validate_annotations(doc) -> tuple[dict | None, str | None]:
    """Normalise an annotations document; return (doc, None) or (None, error)."""
    if not isinstance(doc, dict):
        return None, "body must be a JSON object"
    clips = doc.get("clips", {})
    manual = doc.get("manual_clips", [])
    if not isinstance(clips, dict) or not isinstance(manual, list):
        return None, "clips must be an object and manual_clips a list"
    if len(clips) > 50000 or len(manual) > 5000:
        return None, "too many entries"
    out = empty_annotations()
    for cid, a in clips.items():
        if not SAFE_ID.match(str(cid)) or not isinstance(a, dict):
            return None, f"bad clip entry {cid!r}"
        tags = a.get("tags", [])
        if not isinstance(tags, list) or len(tags) > 50 or not all(isinstance(t, str) and 0 < len(t) <= 40 for t in tags):
            return None, f"{cid}: tags must be up to 50 strings of 1-40 chars"
        rating = a.get("rating", 0)
        if not isinstance(rating, int) or isinstance(rating, bool) or not 0 <= rating <= 5:
            return None, f"{cid}: rating must be an integer 0-5"
        memo = a.get("memo", "")
        if not isinstance(memo, str) or len(memo) > 5000:
            return None, f"{cid}: memo must be a string up to 5000 chars"
        ent = {"tags": list(dict.fromkeys(t.strip() for t in tags if t.strip())), "rating": rating, "memo": memo}
        if isinstance(a.get("updated_at"), str):
            ent["updated_at"] = a["updated_at"][:40]
        if ent["tags"] or ent["rating"] or ent["memo"]:
            out["clips"][cid] = ent
    seen = set()
    for i, c in enumerate(manual):
        if not isinstance(c, dict):
            return None, f"manual_clips[{i}] must be an object"
        cid = c.get("clip_id")
        if not isinstance(cid, str) or not SAFE_ID.match(cid) or cid in seen:
            return None, f"manual_clips[{i}]: bad or duplicate clip_id"
        seen.add(cid)
        if not _rel_ok(c.get("video_path")):
            return None, f"{cid}: video_path must be repo-relative without '..'"
        try:
            st, en = float(c["start_sec"]), float(c["end_sec"])
            imp = None if c.get("impact_sec") is None else float(c["impact_sec"])
        except (KeyError, TypeError, ValueError):
            return None, f"{cid}: start_sec/end_sec must be numbers"
        if not (math.isfinite(st) and math.isfinite(en) and 0 <= st < en) or (
                imp is not None and not (math.isfinite(imp) and st <= imp <= en)):
            return None, f"{cid}: need 0 <= start_sec <= impact_sec <= end_sec"
        kind = c.get("kind") or ("shot" if imp is not None else "rally")
        if kind not in ("shot", "rally"):
            return None, f"{cid}: kind must be shot or rally"
        ent = {"clip_id": cid, "kind": kind, "source": "manual", "video_path": c["video_path"],
               "start_sec": round(st, 3), "end_sec": round(en, 3), "impact_sec": None if imp is None else round(imp, 3)}
        for k, lim in (("match_id", 128), ("player_id", 64), ("label", 200), ("stroke_group", 32),
                       ("stroke_type", 32), ("created_at", 40)):
            v = c.get(k)
            if v is not None:
                if not isinstance(v, str) or len(v) > lim:
                    return None, f"{cid}: {k} must be a string up to {lim} chars"
                ent[k] = v
        if not ent.get("match_id"):
            return None, f"{cid}: match_id missing"
        out["manual_clips"].append(ent)
    reviewed = doc.get("reviewed", {})
    if not isinstance(reviewed, dict) or len(reviewed) > 20000:
        return None, "reviewed must be an object with at most 20000 entries"
    for k, v in reviewed.items():
        if not isinstance(k, str) or not 0 < len(k) <= 600 or not isinstance(v, str) or len(v) > 40:
            return None, "reviewed entries must be short strings"
        out["reviewed"][k] = v
    return out, None


def safe_annotations_path(path: Path, root: Path, work: Path | None = None) -> Path:
    p = (path if path.is_absolute() else root / path).resolve()
    allowed = ((work or root / "work") / "clip_studio").resolve()
    if allowed not in p.parents:
        raise ValueError(f"annotations file must be inside {allowed}: {p}")
    return p


class ViewerHandler(SimpleHTTPRequestHandler):
    server_version = "badminton-viewer/1"
    protocol_version = "HTTP/1.1"  # keep-alive: many small Range requests while seeking
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **EXTRA_TYPES}

    # ---- helpers
    def log_message(self, fmt, *args):  # quieter: only errors
        if not self.server.quiet:
            super().log_message(fmt, *args)

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        port = self.server.server_address[1]
        return host in {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        return origin.lower() in {f"http://{h}" for h in
                                  (f"127.0.0.1:{self.server.server_address[1]}",
                                   f"localhost:{self.server.server_address[1]}",
                                   f"[::1]:{self.server.server_address[1]}")}

    def _route(self) -> str:
        return urllib.parse.urlsplit(self.path).path

    def translate_path(self, path: str) -> str:
        """Map a URL path to a file under the root, or '' when it must not be served."""
        try:
            path = urllib.parse.unquote(urllib.parse.urlsplit(path).path, errors="strict")
        except UnicodeDecodeError:  # e.g. /%ff: refuse instead of dropping the connection
            return ""
        if "\x00" in path or "\\" in path:
            return ""
        parts = [p for p in posixpath.normpath(path).split("/") if p]
        raw_parts = [p for p in path.split("/") if p]
        if ".." in raw_parts or any(p.startswith(".") for p in parts):
            return ""
        root = Path(self.directory).resolve()
        work = getattr(self.server, "work", None)
        if work is not None and parts and parts[0] == "work":  # /work/... from the --work directory
            root, parts = work, parts[1:]
        target = root.joinpath(*parts) if parts else root
        try:
            resolved = target.resolve()
        except (OSError, RuntimeError):
            return ""
        if resolved != root and root not in resolved.parents:
            return ""
        return str(resolved)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    # ---- static files with Range
    def send_head(self):
        # one handler serves a whole keep-alive connection: never carry the previous Range length over
        self._remaining = None
        if not self._host_ok():
            self.send_error(HTTPStatus.FORBIDDEN, "bad Host header")
            return None
        path = self.translate_path(self.path)
        if not path:
            self.send_error(HTTPStatus.FORBIDDEN, "path not allowed")
            return None
        p = Path(path)
        if p.is_dir():
            return super().send_head()  # index.html / listing (handles redirect)
        if not p.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "file not found")
            return None
        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "file not found")
            return None
        size = os.fstat(f.fileno()).st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        status = HTTPStatus.OK
        if rng:
            m = RANGE_RE.match(rng.strip())
            if m and (m.group(1) or m.group(2)):
                a, b = m.group(1), m.group(2)
                if a == "":
                    n = int(b)
                    start, end = max(0, size - n), size - 1
                    ok = n > 0 and size > 0
                else:
                    start = int(a)
                    end = min(int(b), size - 1) if b else size - 1
                    ok = start < size and start <= end
                if not ok:
                    f.close()
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return None
                status = HTTPStatus.PARTIAL_CONTENT
            # malformed or multi-range: ignore the header and send the whole file (allowed by RFC 9110)
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Last-Modified", self.date_time_string(int(os.fstat(f.fileno()).st_mtime)))
        if p.suffix.lower() in (".html", ".json", ".js", ".mjs", ".jsonl"):
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        f.seek(start)
        self._remaining = length
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        try:
            if remaining is None:
                shutil.copyfileobj(source, outputfile)
                return
            while remaining > 0:
                chunk = source.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser cancels range requests all the time while seeking
        finally:
            self._remaining = None

    def list_directory(self, path):
        """No directory listings (they would name dotfiles such as .git); index.html is still served."""
        self.send_error(HTTPStatus.FORBIDDEN, "directory listing disabled")
        return None

    # ---- API
    def do_GET(self):
        if self._route() == "/api/annotations":
            if not self._host_ok():
                return self._json(403, {"ok": False, "error": "bad Host header"})
            return self._json(200, self.server.read_annotations())
        if self._route().startswith("/api/"):
            return self._json(404, {"ok": False, "error": "unknown API"})
        return super().do_GET()

    def do_HEAD(self):
        if self._route().startswith("/api/"):
            return self._json(405, {"ok": False, "error": "method not allowed"})
        return super().do_HEAD()

    def do_POST(self):
        if self._route() != "/api/annotations":
            return self._json(405, {"ok": False, "error": "writes are only allowed to /api/annotations"})
        if not self._host_ok() or not self._origin_ok():
            return self._json(403, {"ok": False, "error": "cross-origin write refused"})
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return self._json(415, {"ok": False, "error": "Content-Type must be application/json"})
        try:
            n = int(self.headers.get("Content-Length") or "-1")
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            return self._json(413 if n > MAX_BODY else 411, {"ok": False, "error": "bad Content-Length"})
        try:
            doc = json.loads(self.rfile.read(n).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return self._json(400, {"ok": False, "error": "invalid JSON"})
        doc, err = validate_annotations(doc)
        if err:
            return self._json(422, {"ok": False, "error": err})
        saved = self.server.write_annotations(doc)
        return self._json(200, {"ok": True, "updated_at": saved["updated_at"],
                                "n_clips": len(saved["clips"]), "n_manual": len(saved["manual_clips"])})

    def _no_write(self):
        return self._json(405, {"ok": False, "error": "method not allowed"})

    do_PUT = do_DELETE = do_PATCH = _no_write


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, root: Path, annotations: Path, quiet=False, work: Path | None = None):
        host = addr[0]
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError(f"refusing to bind a non-loopback address: {host}")
        self.root = root.resolve()
        self.work = None
        if work is not None:
            if not work.is_dir():
                raise ValueError(f"--work directory not found (is the share mounted?): {work}")
            self.work = work.resolve()
        self.annotations = safe_annotations_path(annotations, self.root, self.work)
        self.quiet = quiet
        self._lock = threading.Lock()
        handler = lambda *a, **k: ViewerHandler(*a, directory=str(self.root), **k)  # noqa: E731
        super().__init__(addr, handler)

    def read_annotations(self) -> dict:
        with self._lock:
            if not self.annotations.is_file():
                return empty_annotations()
            try:
                doc = json.loads(self.annotations.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return empty_annotations()
        doc, err = validate_annotations(doc)
        return doc if doc else empty_annotations()

    def write_annotations(self, doc: dict) -> dict:
        doc["updated_at"] = now_iso()
        target = safe_annotations_path(self.annotations, self.root, self.work)  # re-check at write time
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                shutil.copy2(target, target.with_name(target.name + ".bak"))
            fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".annotations.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(doc, f, ensure_ascii=False, indent=1)
                os.replace(tmp, target)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)  # never leave .annotations.*.tmp behind
                raise
        return doc


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="loopback address to bind (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    ap.add_argument("--root", default=str(REPO_ROOT), help="directory to serve (default: repo root)")
    ap.add_argument("--work", default=None,
                    help="serve /work/... from this directory instead of <root>/work "
                         "(e.g. /Volumes/badminton/work, a mounted SMB share)")
    ap.add_argument("--annotations", default=None,
                    help="annotations file (must be under <work>/clip_studio/; "
                         "default <work>/clip_studio/annotations.json)")
    ap.add_argument("--verbose", action="store_true", help="log every request")
    ap.add_argument("--self-test", action="store_true", help="run the built-in tests and exit")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- self-test
def self_test() -> int:
    results = {}
    with tempfile.TemporaryDirectory() as td:
        base = Path(td).resolve()
        root = base / "repo"
        (root / "work" / "clip_studio").mkdir(parents=True)
        (root / "sim").mkdir()
        (root / ".git").mkdir()
        (root / ".git" / "config").write_text("secret")
        (base / "outside.txt").write_text("outside")
        data = bytes(range(256)) * 40  # 10240 bytes
        (root / "work" / "v.mp4").write_bytes(data)
        (root / "sim" / "a.html").write_text("<html>ok</html>")
        (root / "sim" / "idx").mkdir()
        (root / "sim" / "idx" / "index.html").write_text("<html>" + "x" * 300 + "</html>")  # served for /sim/idx/
        try:
            os.symlink(base / "outside.txt", root / "sim" / "link.txt")
            has_symlink = True
        except OSError:
            has_symlink = False

        # configuration refusals
        try:
            ViewerServer(("127.0.0.1", 0), root, root / "work" / "elsewhere.json", quiet=True)
            results["refuse annotations outside work/clip_studio"] = False
        except ValueError:
            results["refuse annotations outside work/clip_studio"] = True
        try:
            ViewerServer(("127.0.0.1", 0), root, root / "work" / "clip_studio" / ".." / ".." / "x.json", quiet=True)
            results["refuse annotations via .."] = False
        except ValueError:
            results["refuse annotations via .."] = True
        try:
            ViewerServer(("0.0.0.0", 0), root, root / "work" / "clip_studio" / "a.json", quiet=True)
            results["refuse non-loopback bind"] = False
        except ValueError:
            results["refuse non-loopback bind"] = True

        ann = root / "work" / "clip_studio" / "annotations.json"
        srv = ViewerServer(("127.0.0.1", 0), root, ann, quiet=True)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        def req(method, path, headers=None, body=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            hdrs = {"Host": f"127.0.0.1:{port}", **(headers or {})}
            if body is not None:
                hdrs.setdefault("Content-Length", str(len(body)))
            for k, v in hdrs.items():
                if v is not None:
                    c.putheader(k, v)
            c.endheaders(body)
            r = c.getresponse()
            out = (r.status, dict((k.lower(), v) for k, v in r.getheaders()), r.read())
            c.close()
            return out

        try:
            s, h, b = req("GET", "/work/v.mp4")
            results["200 full + Accept-Ranges"] = s == 200 and b == data and h.get("accept-ranges") == "bytes"
            s, h, b = req("GET", "/work/v.mp4", {"Range": "bytes=100-199"})
            results["206 bytes=100-199"] = (s == 206 and b == data[100:200]
                                            and h.get("content-range") == f"bytes 100-199/{len(data)}")
            s, h, b = req("GET", "/work/v.mp4", {"Range": "bytes=10000-"})
            results["206 open-ended"] = s == 206 and b == data[10000:]
            s, h, b = req("GET", "/work/v.mp4", {"Range": "bytes=-40"})
            results["206 suffix"] = s == 206 and b == data[-40:]
            s, h, b = req("GET", "/work/v.mp4", {"Range": "bytes=10000-999999"})
            results["206 end clipped to size"] = s == 206 and b == data[10000:]
            s, h, b = req("GET", "/work/v.mp4", {"Range": f"bytes={len(data)}-"})
            results["416 unsatisfiable"] = s == 416 and h.get("content-range") == f"bytes */{len(data)}"
            s, h, b = req("HEAD", "/work/v.mp4", {"Range": "bytes=0-9"})
            results["HEAD range"] = s == 206 and b == b"" and h.get("content-length") == "10"
            s, h, _ = req("GET", "/work/v.mp4")
            results["video/mp4 type"] = h.get("content-type") == "video/mp4"

            leaks = []
            for p in ("/../outside.txt", "/%2e%2e/outside.txt", "/sim/%2e%2e/%2e%2e/outside.txt",
                      "/.git/config", "/%2egit/config", "/sim/..%2f..%2foutside.txt"):
                s, _, b = req("GET", p)
                if s == 200 or b"outside" in b or b"secret" in b:
                    leaks.append(p)
            results["path traversal / dotfiles refused"] = not leaks
            if has_symlink:
                s, _, b = req("GET", "/sim/link.txt")
                results["symlink escape refused"] = s == 403 and b"outside" not in b
            # one keep-alive connection: a small file, then a directory, then the file again
            seq = []
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                for pth in ("/sim/a.html", "/sim/idx/", "/sim/a.html"):  # dir -> its index.html
                    c.putrequest("GET", pth, skip_host=True, skip_accept_encoding=True)
                    c.putheader("Host", f"127.0.0.1:{port}")
                    c.endheaders()
                    r = c.getresponse()
                    body = r.read()
                    seq.append((r.status, int(r.getheader("Content-Length") or -1) == len(body)))
                c.close()
            except OSError:  # a truncated body makes the next response time out
                seq.append(None)
            results["keep-alive: file, dir, file (no truncation)"] = seq == [(200, True)] * 3
            s, _, _ = req("GET", "/sim/")
            results["directory listing refused"] = s == 403
            s, _, _ = req("GET", "/%ff")
            results["bad UTF-8 escape -> 403"] = s == 403
            s, _, _ = req("GET", "/sim/a.html", {"Host": "evil.example:80"})
            results["bad Host refused"] = s == 403

            s, _, b = req("GET", "/api/annotations")
            results["GET empty annotations"] = s == 200 and json.loads(b)["clips"] == {}
            good = json.dumps({"clips": {"LD_rally_001": {"tags": ["フェイント", "ベストラリー"], "rating": 4, "memo": "良い"}},
                               "manual_clips": [{"clip_id": "manual_X_0001", "match_id": "X", "video_path": "work/v.mp4",
                                                 "start_sec": 1, "end_sec": 2.5, "impact_sec": 2}]}).encode()
            s, _, b = req("POST", "/api/annotations", {"Content-Type": "application/json",
                                                       "Origin": f"http://127.0.0.1:{port}"}, good)
            saved = json.loads(ann.read_text(encoding="utf-8")) if ann.is_file() else {}
            results["POST saves annotations"] = (s == 200 and saved.get("clips", {}).get("LD_rally_001", {}).get("rating") == 4
                                                 and saved["manual_clips"][0]["source"] == "manual")
            s, _, b = req("GET", "/api/annotations")
            results["GET returns saved"] = json.loads(b)["clips"]["LD_rally_001"]["tags"] == ["フェイント", "ベストラリー"]
            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "application/json"}, good)
            results["second POST keeps .bak"] = s == 200 and ann.with_name("annotations.json.bak").is_file()

            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "text/plain"}, good)
            results["415 non-JSON content type"] = s == 415
            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "application/json",
                                                       "Origin": "http://evil.example"}, good)
            results["403 cross-origin POST"] = s == 403
            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "application/json"}, b"{bad json")
            results["400 invalid JSON"] = s == 400
            bad = json.dumps({"clips": {}, "manual_clips": [{"clip_id": "m1", "match_id": "X",
                                                              "video_path": "../../outside.txt",
                                                              "start_sec": 0, "end_sec": 1}]}).encode()
            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "application/json"}, bad)
            results["422 manual clip with '..' path"] = s == 422
            bad2 = json.dumps({"clips": {"a": {"rating": 9}}}).encode()
            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "application/json"}, bad2)
            results["422 rating out of range"] = s == 422
            rv = json.dumps({"clips": {}, "reviewed": {'{"k":"shot","c":["cut_drop"]}': "2026-12-15T00:00:00Z"}}).encode()
            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "application/json"}, rv)
            s2, _, b = req("GET", "/api/annotations")
            results["reviewed collections round-trip"] = s == 200 and list(json.loads(b)["reviewed"]) == ['{"k":"shot","c":["cut_drop"]}']
            bad3 = json.dumps({"reviewed": {"k": 5}}).encode()
            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "application/json"}, bad3)
            results["422 bad reviewed entry"] = s == 422
            before = sorted(p.name for p in base.rglob("*"))
            writes = []
            for m, p in (("POST", "/work/x.json"), ("POST", "/api/annotations/../../x"), ("PUT", "/work/v.mp4"),
                         ("DELETE", "/work/v.mp4"), ("POST", "/api/other")):
                s, _, _ = req(m, p, {"Content-Type": "application/json"}, b"{}")
                if s < 400:
                    writes.append(f"{m} {p}")
            after = sorted(p.name for p in base.rglob("*"))
            results["no writes outside work/clip_studio"] = (not writes and set(after) - set(before) <= set()
                                                             and (root / "work" / "v.mp4").read_bytes() == data)
            results["annotations stay in work/clip_studio"] = all(
                p.parent == ann.parent for p in root.rglob("annotations*"))
        finally:
            srv.shutdown()
            srv.server_close()
        # --work: /work/... and annotations from a separate directory (e.g. a mounted SMB share)
        ext = base / "share" / "work"
        (ext / "clip_studio").mkdir(parents=True)
        (ext / "w.mp4").write_bytes(data[:500])
        (base / "share" / "secret.txt").write_text("share-outside")
        try:
            ViewerServer(("127.0.0.1", 0), root, root / "work" / "clip_studio" / "a.json", quiet=True, work=ext)
            results["--work: refuse annotations outside <work>/clip_studio"] = False
        except ValueError:
            results["--work: refuse annotations outside <work>/clip_studio"] = True
        try:
            ViewerServer(("127.0.0.1", 0), root, ext / "clip_studio" / "a.json", quiet=True, work=base / "missing")
            results["--work: refuse a missing directory"] = False
        except ValueError:
            results["--work: refuse a missing directory"] = True
        srv2 = ViewerServer(("127.0.0.1", 0), root, ext / "clip_studio" / "annotations.json", quiet=True, work=ext)
        port = srv2.server_address[1]
        threading.Thread(target=srv2.serve_forever, daemon=True).start()
        try:
            s, h, b = req("GET", "/work/w.mp4", {"Range": "bytes=0-9"})
            results["--work: /work/ served from the share (Range)"] = s == 206 and b == data[:10]
            s, _, _ = req("GET", "/work/v.mp4")
            results["--work: repo work/ not served"] = s == 404
            s, _, b = req("GET", "/sim/a.html")
            results["--work: other paths still from the repo"] = s == 200 and b"ok" in b
            s, _, _ = req("GET", "/work/../secret.txt")
            s2, _, _ = req("GET", "/work/%2e%2e/secret.txt")
            results["--work: no escape from the share"] = s >= 400 and s2 >= 400
            repo_ann = root / "work" / "clip_studio" / "annotations.json"
            repo_before = repo_ann.read_bytes() if repo_ann.exists() else None
            body = json.dumps({"clips": {"c1": {"rating": 3}}}).encode()
            s, _, _ = req("POST", "/api/annotations", {"Content-Type": "application/json"}, body)
            share_ann = ext / "clip_studio" / "annotations.json"
            results["--work: annotations written to the share"] = (
                s == 200 and share_ann.is_file() and '"c1"' in share_ann.read_text(encoding="utf-8")
                and (repo_ann.read_bytes() if repo_ann.exists() else None) == repo_before)
        finally:
            srv2.shutdown()
            srv2.server_close()
    ok = all(results.values())
    for k, v in results.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("self-test", "PASSED" if ok else "FAILED", f"({sum(results.values())}/{len(results)})")
    return 0 if ok else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    root = Path(args.root).resolve()
    work = Path(args.work).expanduser() if args.work else None
    ann = Path(args.annotations) if args.annotations else (work or root / "work") / "clip_studio" / "annotations.json"
    try:
        srv = ViewerServer((args.host, args.port), root, ann, quiet=not args.verbose, work=work)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    host = f"[{args.host}]" if ":" in args.host else args.host
    print(f"serving {root} on http://{host}:{srv.server_address[1]}/  (annotations -> {srv.annotations})")
    if srv.work:
        print(f"  /work/ -> {srv.work}")
    print(f"  Clip Studio:   http://{host}:{srv.server_address[1]}/sim/viewer/clip_studio.html")
    print(f"  Avatar Studio: http://{host}:{srv.server_address[1]}/sim/viewer/avatar_studio.html")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
