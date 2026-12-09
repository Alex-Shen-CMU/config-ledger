"""Run browser UI: filter JSON, token / Host checks, cached search, refresh, export (issue #6)."""

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone

import pytest

from config_ledger import runs as r
from config_ledger.cli import main
from config_ledger.ui import RunCache, UIServer, run_result
from tests.test_runs import _cli, _run, _set_created

# --- RunFilter JSON -------------------------------------------------------------------------


def test_run_filter_json_round_trip():
    run_filter = r.RunFilter(
        namespaces=("train",), every_labels=("favorite",), any_labels=("a", "b"),
        no_labels=("trash",), targets=("Trainer",), versions=("2",),
        where=(r.parse_where("*.learning_rate=0.1,0.2"), r.parse_where("x=1:"),
               r.parse_where("y=:3.5")),
        since=datetime(2026, 1, 1, tzinfo=timezone.utc),
        until=datetime(2026, 2, 1, 6, 30, tzinfo=timezone.utc),
        sweep_folder_ids=frozenset({"f1", "f2"}))
    data = json.loads(json.dumps(run_filter.to_json()))
    assert r.RunFilter.from_json(data) == run_filter
    assert r.RunFilter.from_json(r.RunFilter().to_json()) == r.RunFilter()


def test_run_filter_from_json_hand_written():
    run_filter = r.RunFilter.from_json({"where": ["k=1,2", {"key": "n", "low": 1}],
                                        "since": "2026-03-01", "until": "2026-03-01"})
    assert run_filter.where == (r.Where("k", values=("1", "2")), r.Where("n", low=1.0))
    assert run_filter.since == datetime(2026, 3, 1, tzinfo=timezone.utc)
    assert run_filter.until == datetime(2026, 3, 2, tzinfo=timezone.utc)  # bare date: inclusive
    assert run_filter.sweep_folder_ids is None


@pytest.mark.parametrize("data, match", [
    ({"labels": ["x"]}, "unknown run filter key"),
    ({"namespaces": "train"}, "list of strings"),
    ({"where": [3]}, "'where' item"),
    ({"since": "someday"}, "not an ISO date"),
    ({"no_labels": ["a,b"]}, "invalid run label"),
])
def test_run_filter_from_json_rejects(data, match):
    with pytest.raises(ValueError, match=match):
        r.RunFilter.from_json(data)


# --- server ---------------------------------------------------------------------------------


@pytest.fixture
def ui(ledger):
    cache = RunCache(ledger)
    server = UIServer(cache, port=0, token="secret-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _request(server, path, body=None, token="cookie", host=None, content_type="application/json"):
    """(status, headers, body bytes). token: "cookie" sends the session cookie, None nothing,
    anything else as ?token=."""
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}{path}"
    headers = {"Host": host or f"localhost:{port}"}
    if token == "cookie":
        headers["Cookie"] = f"{server.cookie_name}={server.token}"
    elif token is not None:
        url += ("&" if "?" in path else "?") + f"token={token}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = content_type
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(request) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def _search(server, **query):
    status, _, body = _request(server, "/api/search", query)
    assert status == 200, body
    return json.loads(body)


def test_page_needs_token_and_sets_cookie(ui):
    assert _request(ui, "/", token=None)[0] == 403
    assert _request(ui, "/", token="wrong")[0] == 403
    status, headers, body = _request(ui, "/", token=ui.token)
    assert status == 200 and b"config-ledger runs" in body
    cookie = headers["Set-Cookie"]
    assert cookie.startswith(f"{ui.cookie_name}={ui.token};")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert "Content-Security-Policy" in headers
    assert _request(ui, "/")[0] == 200  # cookie alone


@pytest.mark.parametrize("path, body", [("/api/meta", None), ("/api/search", {}),
                                        ("/api/export", {}), ("/api/refresh", {})])
def test_api_needs_token(ui, path, body):
    assert _request(ui, path, body, token=None)[0] == 403
    assert _request(ui, path, body, token="nope")[0] == 403
    assert _request(ui, path, body)[0] == 200


def test_host_header_checked(ui):
    port = ui.server_address[1]
    assert _request(ui, "/api/meta", host=f"evil.example:{port}")[0] == 403
    for host in ("localhost:9000", f"127.0.0.1:{port}", "[::1]:1"):  # any port: ssh -L
        assert _request(ui, "/api/meta", host=host)[0] == 200


def test_post_must_be_json(ui):
    status, _, body = _request(ui, "/api/search", {}, content_type="text/plain")
    assert status == 400 and b"application/json" in body


def test_bad_query_is_400(ui):
    for query in ({"since": "someday"}, {"bogus": 1}, {"sweep_folder_ids": []}):
        status, _, body = _request(ui, "/api/search", query)
        assert status == 400, body
        assert "error" in json.loads(body)


def test_unknown_path_is_404(ui):
    assert _request(ui, "/api/nope")[0] == 404


def test_search_matches_find_runs(ui, ledger, tmp_path):
    _, fav = _run(ledger, tmp_path, labels=["favorite"], learning_rate=0.1)
    _, trash = _run(ledger, tmp_path, labels=["trash"], learning_rate=0.5)
    _, plain = _run(ledger, tmp_path, learning_rate=0.2, seed=3)
    _, other = _run(ledger, tmp_path, namespace="evaluate", learning_rate=0.1)
    _request(ui, "/api/refresh", {})
    queries = [
        {},
        {"namespaces": ["train"]},
        {"any_labels": ["favorite", "trash"]},
        {"no_labels": ["trash"], "namespaces": ["train"]},
        {"where": ["*.learning_rate=0.1:0.3"]},
        {"where": ["*.learning_rate=0.1"], "invert": True, "namespaces": ["train"]},
        {"targets": ["Trainer"], "versions": ["1"]},
    ]
    for query in queries:
        got = _search(ui, **query)
        query = dict(query)
        invert = query.pop("invert", False)
        expected = r.find_runs(ledger, r.RunFilter.from_json(query), invert=invert)
        assert [x["folder_id"] for x in got["runs"]] == [x.folder_id for x in expected], query
        assert got["count"] == len(expected)
    assert {x["folder_id"] for x in _search(ui, namespaces=["train"], invert=True)["runs"]} \
        == set()  # scope is not inverted
    assert {x["folder_id"] for x in _search(ui, any_labels=["favorite"])["runs"]} \
        == {fav.folder_id}
    assert trash and plain and other


def test_result_has_metadata(ui, ledger, tmp_path):
    folder, entry = _run(ledger, tmp_path, labels=["favorite"])
    _request(ui, "/api/refresh", {})
    (result,) = _search(ui)["runs"]
    assert result["folder_id"] == entry.folder_id
    assert result["namespace"] == "train"
    assert result["output_folder"] == str(folder.resolve())
    assert result["labels"] == ["favorite"]
    assert result["created"] is not None
    targets = {(v["target"].rsplit(".", 1)[-1], v["version"]) for v in
               result["versioned_configs"]}
    assert {name for name, _ in targets} == {"Method", "Trainer"}
    assert all(v["prefixes"] for v in result["versioned_configs"])
    assert result["config"]  # the flat config


def test_cache_is_stale_until_refresh(ui, ledger, tmp_path):
    assert _search(ui)["count"] == 0
    _run(ledger, tmp_path)
    assert _search(ui)["count"] == 0  # cached
    status, _, body = _request(ui, "/api/refresh", {})
    assert status == 200 and json.loads(body)["count"] == 1
    assert _search(ui)["count"] == 1


def test_meta(ui, ledger, tmp_path):
    _run(ledger, tmp_path, labels=["favorite"])
    _run(ledger, tmp_path, labels=["x y"], namespace="evaluate", seed=2)
    status, _, body = _request(ui, "/api/refresh", {})
    meta = json.loads(body)
    assert meta["namespaces"] == ["evaluate", "train"]
    assert meta["labels"] == ["favorite", "x y"]
    assert any(k.endswith("learning_rate") for k in meta["keys"])
    assert {c["target"].rsplit(".", 1)[-1] for c in meta["classes"]} == {"Method", "Trainer"}
    assert meta["count"] == 2 and meta["ledger"] == str(ledger.root)


def test_date_filter_in_ui(ui, ledger, tmp_path):
    old, _ = _run(ledger, tmp_path)
    new, b = _run(ledger, tmp_path, seed=1)
    _set_created(old, "2026-01-01T12:00:00+00:00")
    _set_created(new, "2026-06-01T12:00:00+00:00")
    _request(ui, "/api/refresh", {})
    assert [x["folder_id"] for x in _search(ui, since="2026-03-01")["runs"]] == [b.folder_id]
    assert _search(ui, until="2026-01-01")["count"] == 1  # bare date includes the day
    assert _search(ui, since="2026-01-02", until="2026-05-31")["count"] == 0


def test_export_is_runs_json(ui, ledger, tmp_path, capsys):
    _run(ledger, tmp_path, labels=["favorite"], learning_rate=0.1)
    _run(ledger, tmp_path, learning_rate=0.5)
    _request(ui, "/api/refresh", {})
    status, headers, body = _request(ui, "/api/export", {"any_labels": ["favorite"]})
    assert status == 200
    assert headers["Content-Disposition"].startswith('attachment; filename="runs-')
    assert _cli(ledger, "runs", "--any-label", "favorite", "--json") == 0
    assert body.decode() == capsys.readouterr().out.rstrip("\n")


def test_search_result_is_to_json_plus_versions(ledger, tmp_path):
    _run(ledger, tmp_path)
    (run,) = r.find_runs(ledger)
    result = run_result(run)
    assert {k: v for k, v in result.items() if k != "versioned_configs"} == run.to_json()


def test_sweep_filter_in_ui(ui, ledger, tmp_path):
    pytest.importorskip("hydra")
    from config_ledger.hydra import sweeps
    from tests.test_sweeps import GRID, _compose, _driver_config

    sweeps.write_sweep_manifest(ledger, "train", _driver_config(), GRID, _compose)
    in_sweep = {_run(ledger, tmp_path, learning_rate=lr)[1].folder_id for lr in (0.1, 0.2)}
    _run(ledger, tmp_path, learning_rate=0.9)
    meta = json.loads(_request(ui, "/api/refresh", {})[2])
    assert meta["sweeps"]["train"] == ["lr_sweep"] and meta["sweep_available"]
    got = _search(ui, namespaces=["train"], sweep="lr_sweep")
    assert {x["folder_id"] for x in got["runs"]} == in_sweep
    status, _, body = _request(ui, "/api/search", {"sweep": "lr_sweep"})
    assert status == 400 and b"exactly one namespace" in body


def test_scope_fixed_at_launch(ledger, tmp_path):
    _run(ledger, tmp_path)
    _run(ledger, tmp_path, namespace="evaluate", seed=4)
    cache = RunCache(ledger, namespaces=["evaluate"])
    assert {run.namespace for run in cache.search({})} == {"evaluate"}
    assert cache.search({"namespaces": ["train"]}) == []
    assert cache.meta()["namespaces"] == ["evaluate"]


def test_cli_port_in_use(ledger, capsys):
    cache = RunCache(ledger)
    with UIServer(cache, port=0) as busy:
        port = busy.server_address[1]
        assert main(["ui", "--ledger", str(ledger.root), "--port", str(port)]) == 2
    assert "cannot listen" in capsys.readouterr().err


# --- scan progress (issue #14) ---------------------------------------------------------------


def test_iter_runs_progress_known_total(ledger, tmp_path):
    for seed in range(3):
        _run(ledger, tmp_path, seed=seed)
    calls = []
    found = list(r.iter_runs(ledger, progress=lambda d, t: calls.append((d, t))))
    assert len(found) == 3
    totals = {t for _, t in calls}
    assert len(totals) == 1 and None not in totals
    done = [d for d, _ in calls]
    assert done[0] == 0 and done == sorted(done) and done[-1] == totals.pop()


def test_iter_runs_progress_unknown_total_with_roots(ledger, tmp_path):
    _run(ledger, tmp_path)
    calls = []
    found = list(r.iter_runs(ledger, roots=[tmp_path], progress=lambda d, t: calls.append((d, t))))
    assert len(found) == 1
    assert calls[0] == (0, None) and all(t is None for _, t in calls)
    assert [d for d, _ in calls] == sorted(d for d, _ in calls) and calls[-1][0] >= 1


def test_refresh_reports_progress(ledger, tmp_path):
    for seed in range(3):
        _run(ledger, tmp_path, seed=seed)
    cache = RunCache(ledger)
    seen = []
    cache.refresh(lambda p: seen.append(dict(p)))
    assert {p["phase"] for p in seen} == {"scanning", "dates"}
    assert seen[-1]["phase"] == "dates" and seen[-1]["done"] == seen[-1]["total"] == 3
    assert all(p["running"] for p in seen)
    assert cache.progress() == {"running": False}


def test_refresh_failure_clears_progress(ledger, monkeypatch):
    cache = RunCache(ledger)
    monkeypatch.setattr("config_ledger.ui.iter_runs",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError, match="boom"):
        cache.refresh()
    assert cache.progress() == {"running": False}


def test_status_endpoint(ui):
    assert _request(ui, "/api/refresh/status", token=None)[0] == 403
    status, _, body = _request(ui, "/api/refresh/status")
    assert status == 200 and json.loads(body) == {"running": False}


def test_status_reports_scan_in_flight(ui, ledger, tmp_path, monkeypatch):
    _run(ledger, tmp_path)
    started, release = threading.Event(), threading.Event()
    original = r.RunInfo.created_at

    def slow(self):
        started.set()
        release.wait(5)
        return original(self)

    monkeypatch.setattr(r.RunInfo, "created_at", slow)
    worker = threading.Thread(target=_request, args=(ui, "/api/refresh", {}))
    worker.start()
    assert started.wait(5)
    status = json.loads(_request(ui, "/api/refresh/status")[2])
    release.set()
    worker.join(5)
    assert status["running"] and status["phase"] == "dates" and status["total"] == 1
