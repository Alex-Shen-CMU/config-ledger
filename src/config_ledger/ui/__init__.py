"""A local, read-only browser UI for searching runs: ``config-ledger ui --ledger L``.

A stdlib :class:`~http.server.ThreadingHTTPServer` serves one self-contained page
(``index.html``, no CDN) and a small JSON API over a cached scan of the runs in scope:

* ``GET /``: the page. ``GET /?token=T`` also sets the session cookie.
* ``GET /api/meta``: namespaces, labels, ``(class, version)`` pairs, flat config keys and sweeps
  seen in the scan, plus when the scan ran.
* ``POST /api/search``: a query (below) in, ``{"runs": [...], "count": N}`` out. Each run is
  :meth:`~config_ledger.runs.RunInfo.to_json` plus ``versioned_configs``.
* ``POST /api/export``: the same query; the matches exactly as ``config-ledger runs --json``
  prints them, as a download.
* ``POST /api/refresh``: rescan (answers when done, with the new meta).
* ``GET /api/refresh/status``: progress of the scan in flight, if any (see
  :meth:`RunCache.progress`); poll it while ``POST /api/refresh`` is pending.

A query is :meth:`RunFilter.from_json <config_ledger.runs.RunFilter.from_json>` input (minus
``sweep_folder_ids``) plus ``invert`` (bool) and ``sweep`` (a sweep name; extra ``[hydra]``,
one namespace). Filtering runs :meth:`RunFilter.matches <config_ledger.runs.RunFilter.matches>`
on the cached runs, so the UI and ``config-ledger runs`` select the same runs, except that the
UI only sees runs as of the last scan. Namespaces are scope, as in ``find_runs``; the scope of
the scan itself (``namespaces`` / ``roots``) is fixed when the server starts.

**Security.** Meant for a shared login node, where any local user can connect to a port. Every
request needs the session token (a random ``secrets.token_urlsafe``, printed once in the URL,
never on the command line): the ``?token=`` query or the ``HttpOnly; SameSite=Strict`` cookie
it sets. Requests whose ``Host`` is not a loopback name or the bound host are refused (DNS
rebinding); API ``POST`` bodies must be ``application/json`` (no cross-site form posts). The UI
never writes to the ledger.

Status (2026-12-09): introduced (issue #6); scan progress (issue #14).
"""

from __future__ import annotations

import hmac
import importlib.util
import json
import os
import secrets
import socket
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from config_ledger.identity import version_nodes
from config_ledger.runs import RunFilter, RunInfo, iter_runs
from config_ledger.store import Ledger

__all__ = ["RunCache", "UIServer", "serve"]

DEFAULT_PORT = 8765
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_MAX_BODY = 1 << 20


@dataclass
class _Scan:
    runs: list[RunInfo]
    scanned_at: datetime
    seconds: float


class RunCache:
    """The runs in scope as of the last :meth:`refresh`, with creation dates resolved, so that
    searching never touches the filesystem (except to read sweep CSVs)."""

    def __init__(self, ledger: Ledger, namespaces: Sequence[str] = (),
                 roots: Sequence[str | os.PathLike[str]] = ()) -> None:
        self.ledger = ledger
        self.namespaces = list(namespaces)
        self.roots = list(roots)
        self._lock = threading.Lock()
        self._scan: _Scan | None = None
        self._progress: dict[str, Any] = {"running": False}

    def progress(self) -> dict[str, Any]:
        """The scan in flight: ``running``; and while running ``phase`` (``"scanning"`` folders,
        then ``"dates"`` of the runs found), ``done``, ``total`` (None if not known up front),
        ``runs`` (found so far) and ``elapsed`` seconds."""
        return dict(self._progress)

    def refresh(self, on_progress: Callable[[dict[str, Any]], None] | None = None) -> _Scan:
        """Rescan. Calls ``on_progress`` with :meth:`progress` as the scan advances. Scans do
        not overlap: a refresh during a scan waits, then scans again."""
        with self._lock:
            start = time.monotonic()
            found: list[RunInfo] = []

            def report(phase: str, done: int, total: int | None) -> None:
                self._progress = {"running": True, "phase": phase, "done": done, "total": total,
                                  "runs": len(found), "elapsed": round(time.monotonic() - start, 1)}
                if on_progress:
                    on_progress(self._progress)

            try:
                for run in iter_runs(self.ledger, self.namespaces, self.roots,
                                     progress=lambda d, t: report("scanning", d, t)):
                    found.append(run)
                for i, run in enumerate(found):
                    if i % 50 == 0:
                        report("dates", i, len(found))
                    run.created_at()  # resolve the fallback now, not during a search
                report("dates", len(found), len(found))
                self._scan = _Scan(found, datetime.now(timezone.utc), time.monotonic() - start)
                return self._scan
            finally:
                self._progress = {"running": False}

    @property
    def scan(self) -> _Scan:
        scan = self._scan
        return scan if scan is not None else self.refresh()

    def search(self, query: dict[str, Any]) -> list[RunInfo]:
        """The cached runs a query selects (see the module docstring)."""
        query = dict(query)
        invert = bool(query.pop("invert", False))
        sweep = query.pop("sweep", None) or None
        if "sweep_folder_ids" in query:
            raise ValueError("give 'sweep' (a sweep name), not 'sweep_folder_ids'")
        run_filter = RunFilter.from_json(query)
        if sweep is not None:
            run_filter = _with_sweep(self.ledger, run_filter, sweep)
        scope = set(run_filter.namespaces)
        return [run for run in self.scan.runs
                if (not scope or run.namespace in scope) and run_filter.matches(run) != invert]

    def meta(self) -> dict[str, Any]:
        scan = self.scan
        labels: set[str] = set()
        keys: set[str] = set()
        classes: set[tuple[str, str]] = set()
        namespaces = set(self.namespaces)
        for run in scan.runs:
            namespaces.add(run.namespace)
            labels.update(run.labels)
            keys.update(run.row)
            classes.update(version_nodes(run.row))
        return {
            "ledger": str(self.ledger.root),
            "roots": [str(r) for r in self.roots],
            "namespaces": sorted(namespaces),
            "labels": sorted(labels),
            "classes": [{"target": t, "version": v} for t, v in sorted(classes)],
            "keys": sorted(keys),
            "sweeps": {ns: _sweep_names(self.ledger, ns) for ns in sorted(namespaces)},
            "sweep_available": _hydra_available(),
            "scanned_at": scan.scanned_at.isoformat(timespec="seconds"),
            "scan_seconds": round(scan.seconds, 3),
            "count": len(scan.runs),
        }


def _hydra_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("hydra", "pandas"))


def _sweep_names(ledger: Ledger, namespace: str) -> list[str]:
    directory = ledger.root / "sweeps" / namespace  # config_ledger.hydra.sweeps.sweep_dir
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_dir())


def _with_sweep(ledger: Ledger, run_filter: RunFilter, sweep: str) -> RunFilter:
    if len(run_filter.namespaces) != 1:
        raise ValueError("a sweep filter needs exactly one namespace")
    try:
        from config_ledger.hydra.sweeps import sweep_folder_ids
    except ImportError as exc:
        raise ImportError("sweep filters need Hydra: pip install 'config-ledger[hydra]'") from exc
    return replace(run_filter,
                   sweep_folder_ids=sweep_folder_ids(ledger, run_filter.namespaces[0], sweep))


def run_result(run: RunInfo) -> dict[str, Any]:
    """A search result: :meth:`RunInfo.to_json` plus ``versioned_configs``, one item per
    ``(class, version)`` the current config uses, with the row prefixes of its nodes."""
    nodes = version_nodes(run.row)
    return {**run.to_json(),
            "versioned_configs": [{"target": t, "version": v, "prefixes": p}
                                  for (t, v), p in sorted(nodes.items())]}


def _page() -> bytes:
    return files("config_ledger.ui").joinpath("index.html").read_bytes()


class _Handler(BaseHTTPRequestHandler):
    server: UIServer
    server_version = "config-ledger-ui"

    # --- plumbing ---------------------------------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (stdlib signature)
        if self.server.verbose:
            super().log_message(format, *args)

    def _send(self, status: int, body: bytes, content_type: str,
              headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Any, status: int = HTTPStatus.OK,
              headers: dict[str, str] | None = None) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json", headers)

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _host_ok(self) -> bool:
        host = self.headers.get("Host", "")
        name = urlsplit(f"//{host}").hostname or ""
        return name in self.server.allowed_hosts

    def _token_ok(self, query_token: str | None) -> bool:
        expected = self.server.token.encode()
        if query_token is not None and hmac.compare_digest(query_token.encode(), expected):
            return True
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except Exception:  # a malformed Cookie header is just no cookie
            return False
        morsel = cookie.get(self.server.cookie_name)
        return morsel is not None and hmac.compare_digest(morsel.value.encode(), expected)

    def _check(self) -> tuple[str, str | None] | None:
        """Path and query token of an allowed request, else respond and return None."""
        url = urlsplit(self.path)
        token = parse_qs(url.query).get("token", [None])[0]
        if not self._host_ok():
            self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
            return None
        if not self._token_ok(token):
            self._error(HTTPStatus.FORBIDDEN,
                        "missing or wrong token: open the URL config-ledger ui printed")
            return None
        return url.path, token

    def _body(self) -> dict[str, Any]:
        if self.headers.get_content_type() != "application/json":
            raise _BadRequest("POST bodies must be application/json")
        length = int(self.headers.get("Content-Length") or 0)
        if length > _MAX_BODY:
            raise _BadRequest("request body too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw)
        except ValueError as exc:
            raise _BadRequest(f"invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise _BadRequest("request body must be a JSON object")
        return body

    # --- routes -----------------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (stdlib name)
        checked = self._check()
        if checked is None:
            return
        path, token = checked
        if path == "/":
            # The page itself drops ?token= from the address bar. Not a redirect: a Strict
            # cookie may be withheld on a redirect that started with a cross-site click.
            headers = {"Content-Security-Policy":
                       "default-src 'none'; script-src 'unsafe-inline'; "
                       "style-src 'unsafe-inline'; connect-src 'self'; img-src data:"}
            if token is not None:
                headers["Set-Cookie"] = (f"{self.server.cookie_name}={self.server.token}; "
                                         "Path=/; HttpOnly; SameSite=Strict")
            self._send(HTTPStatus.OK, _page(), "text/html; charset=utf-8", headers)
        elif path == "/api/meta":
            self._api(lambda: self.server.cache.meta())
        elif path == "/api/refresh/status":
            self._api(lambda: self.server.cache.progress())
        else:
            self._error(HTTPStatus.NOT_FOUND, f"no such page: {path}")

    def do_POST(self) -> None:  # noqa: N802 (stdlib name)
        checked = self._check()
        if checked is None:
            return
        path, _ = checked
        cache = self.server.cache
        if path == "/api/search":
            def search() -> dict[str, Any]:
                found = cache.search(self._body())
                return {"runs": [run_result(run) for run in found], "count": len(found),
                        "scanned_at": cache.scan.scanned_at.isoformat(timespec="seconds")}
            self._api(search)
        elif path == "/api/export":
            try:
                found = cache.search(self._body())
            except Exception as exc:
                self._api_error(exc)
                return
            body = json.dumps([run.to_json() for run in found], indent=2).encode()
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self._send(HTTPStatus.OK, body, "application/json",
                       {"Content-Disposition": f'attachment; filename="runs-{stamp}.json"'})
        elif path == "/api/refresh":
            def refresh() -> dict[str, Any]:
                self._body()  # same content-type rule as every POST
                cache.refresh()
                return cache.meta()
            self._api(refresh)
        else:
            self._error(HTTPStatus.NOT_FOUND, f"no such endpoint: {path}")

    def _api(self, func: Any) -> None:
        try:
            payload = func()
        except Exception as exc:
            self._api_error(exc)
            return
        self._json(payload)

    def _api_error(self, exc: Exception) -> None:
        if isinstance(exc, _BadRequest):
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        elif isinstance(exc, (ValueError, ImportError, FileNotFoundError)):
            self._error(HTTPStatus.BAD_REQUEST, f"{type(exc).__name__}: {exc}")
        else:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")


class _BadRequest(Exception):
    pass


class UIServer(ThreadingHTTPServer):
    """The UI server over ``cache``. ``port=0`` picks a free port (see :attr:`url`)."""

    daemon_threads = True

    def __init__(self, cache: RunCache, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                 token: str | None = None, verbose: bool = False) -> None:
        if ":" in host:
            self.address_family = socket.AF_INET6
        super().__init__((host, port), _Handler)
        self.cache = cache
        self.token = token or secrets.token_urlsafe(32)
        self.verbose = verbose
        self.allowed_hosts = _LOOPBACK_HOSTS | {host}
        if host not in _LOOPBACK_HOSTS:  # reachable from elsewhere: by this machine's names
            self.allowed_hosts |= {socket.gethostname(), socket.getfqdn()}
        self.cookie_name = f"config_ledger_ui_{self.server_address[1]}"

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        shown = f"[{host}]" if ":" in str(host) else host
        return f"http://{shown}:{port}/?token={self.token}"


def _terminal_progress() -> Callable[[dict[str, Any]], None]:
    """A progress line on stdout (rewritten in place on a terminal; just a start message
    otherwise, so logs are not flooded)."""
    tty = sys.stdout.isatty()
    last = [0.0]
    if not tty:
        print("Scanning runs...", flush=True)

    def show(p: dict[str, Any]) -> None:
        now = time.monotonic()
        total = p["total"]
        if not tty or (now - last[0] < 0.1 and p["done"] != total):
            return
        last[0] = now
        if p["phase"] == "scanning":
            text = (f"Scanning runs... {p['done']}/{total} folders" if total is not None
                    else f"Scanning runs... {p['done']} folders, {p['runs']} run(s) found")
        else:
            text = f"Reading creation dates... {p['done']}/{total}"
        sys.stdout.write(f"\r\033[K{text}")
        sys.stdout.flush()

    return show


def serve(ledger: Ledger, namespaces: Sequence[str] = (),
          roots: Sequence[str | os.PathLike[str]] = (), host: str = "127.0.0.1",
          port: int = DEFAULT_PORT, verbose: bool = False) -> None:
    """Scan, print the URL and serve until interrupted."""
    cache = RunCache(ledger, namespaces, roots)
    server = UIServer(cache, host=host, port=port, verbose=verbose)  # a busy port fails first
    scan = cache.refresh(_terminal_progress())
    if sys.stdout.isatty():
        sys.stdout.write("\r\033[K")
    print(f"Scanned {len(scan.runs)} run(s) in {scan.seconds:.1f}s.")
    print(f"Serving the run browser of {Path(ledger.root)} at\n\n    {server.url}\n")
    if host not in _LOOPBACK_HOSTS:
        print(f"Warning: listening on {host}, not only on this machine's loopback.")
    print(f"From a laptop: ssh -L {server.server_address[1]}:localhost:"
          f"{server.server_address[1]} <this host>, then open the URL. Ctrl-C stops.")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
