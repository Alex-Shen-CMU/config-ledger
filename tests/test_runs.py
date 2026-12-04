"""Run labels, filters, search, label and delete (issue #7)."""

import json
import shutil
import warnings
from datetime import datetime, timezone

import pytest

from config_ledger import maintenance as m
from config_ledger import runs as r
from config_ledger.cli import main
from config_ledger.store import RUN_MANIFEST_FILENAME, LabelWarning, Ledger, validate_label
from config_ledger.versions import FRESH
from tests.conftest import MiningGoldTrainer, make_config


def _run(ledger, tmp_path, labels=(), parent="out", namespace="train", **fields):
    return ledger.resolve_output_folder(namespace, tmp_path / parent, make_config(**fields),
                                        additional_run_labels=labels)


def _manifest(folder):
    return json.loads((folder / RUN_MANIFEST_FILENAME).read_text())


def _cli(ledger, *args):
    return main([*args[:1], "--ledger", str(ledger.root), *args[1:]])


def _ids(found):
    return {run.folder_id for run in found}


# --- labels in the manifest -----------------------------------------------------------------


@pytest.mark.parametrize("label", ["favorite", "trash", "lr sweep 2", "a_b-c", "X1"])
def test_valid_labels(label):
    assert validate_label(label) == label


@pytest.mark.parametrize("label", ["", " ", " lead", "trail ", "a,b", 'q"', "a:b", "é", 3, None])
def test_invalid_labels(label):
    with pytest.raises(ValueError, match="invalid run label"):
        validate_label(label)


def test_manifest_has_created_and_empty_labels(ledger, tmp_path):
    folder, _ = _run(ledger, tmp_path)
    manifest = _manifest(folder)
    assert manifest["labels"] == []
    created = manifest["created"]
    _run(ledger, tmp_path, labels=["x"])
    assert _manifest(folder)["created"] == created  # never changed


def test_labels_from_config_and_kwarg_are_merged_sorted(ledger, tmp_path):
    folder, _ = _run(ledger, tmp_path, labels=["b", "a"], run_labels=["c", "a"])
    assert _manifest(folder)["labels"] == ["a", "b", "c"]


def test_run_labels_key_is_not_identity(ledger, tmp_path):
    _, plain = _run(ledger, tmp_path)
    _, labeled = _run(ledger, tmp_path, run_labels=["favorite"])
    assert plain.folder_id == labeled.folder_id


def test_rerun_warns_for_labels_already_present_and_never_removes(ledger, tmp_path):
    folder, _ = _run(ledger, tmp_path, run_labels=["a", "b"])
    with pytest.warns(LabelWarning, match="already has label 'a'"):
        _run(ledger, tmp_path, run_labels=["a"])
    assert _manifest(folder)["labels"] == ["a", "b"]  # dropping b from the config keeps it


def test_invalid_config_label_raises_before_claiming(ledger, tmp_path):
    with pytest.raises(ValueError, match="invalid run label"):
        _run(ledger, tmp_path, run_labels=["bad,label"])
    assert not (tmp_path / "out").exists()


def test_labels_survive_rebuild(ledger, tmp_path):
    folder, entry = _run(ledger, tmp_path, labels=["favorite"])
    shutil.rmtree(ledger.root)
    m.rebuild(ledger, [tmp_path / "out"], apply=True)
    assert _manifest(folder)["labels"] == ["favorite"]
    assert _ids(r.find_runs(ledger, r.RunFilter(every_labels=["favorite"]))) == {entry.folder_id}


# --- enumerating runs -----------------------------------------------------------------------


def test_output_dirs_are_recorded(ledger, tmp_path):
    _run(ledger, tmp_path, parent="a")
    _run(ledger, tmp_path, parent="b", seed=1)
    _run(ledger, tmp_path, parent="a", seed=2)
    assert ledger.output_dirs("train") == [(tmp_path / "a").resolve(), (tmp_path / "b").resolve()]


def test_find_runs_in_every_namespace(ledger, tmp_path):
    _, a = _run(ledger, tmp_path)
    _, b = _run(ledger, tmp_path, namespace="evaluate", parent="eval")
    assert _ids(r.find_runs(ledger)) == {a.folder_id, b.folder_id}
    assert _ids(r.find_runs(ledger, r.RunFilter(namespaces=["evaluate"]))) == {b.folder_id}


def test_unrelated_folders_in_output_dir_are_ignored(ledger, tmp_path):
    _, a = _run(ledger, tmp_path)
    (tmp_path / "out" / "notes.txt").write_text("hi")
    (tmp_path / "out" / "random_dir").mkdir()
    _run(ledger, tmp_path, namespace="evaluate")  # same parent dir, other namespace
    assert _ids(r.find_runs(ledger, r.RunFilter(namespaces=["train"]))) == {a.folder_id}


def test_runs_without_registry_are_found_through_the_index(ledger, tmp_path):
    _, a = _run(ledger, tmp_path)
    shutil.rmtree(ledger.output_dirs_dir("train"))  # a namespace older than the registry
    assert _ids(r.find_runs(ledger)) == {a.folder_id}


def test_unversioned_runs_are_found_through_the_registry(ledger, tmp_path):
    config = {"thing": {"_target_": "builtins.dict", "x": 1}}
    folder, entry = ledger.resolve_output_folder("raw", tmp_path / "raw", config)
    assert ledger.versions("raw").folder_entries(entry.folder_id) == []
    assert _ids(r.find_runs(ledger)) == {entry.folder_id}


def test_roots_override(ledger, tmp_path):
    folder, a = _run(ledger, tmp_path)
    moved = tmp_path / "moved" / "deep"
    moved.mkdir(parents=True)
    shutil.move(str(folder), str(moved))
    assert r.find_runs(ledger) == []
    assert _ids(r.find_runs(ledger, roots=[tmp_path / "moved"])) == {a.folder_id}


def test_rebuild_registers_output_dirs(ledger, tmp_path):
    folder, a = _run(ledger, tmp_path)
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.move(str(folder), str(moved))
    outcomes = m.rebuild(ledger, [moved])
    assert any(o.status == m.WOULD_ADD and o.detail == "output dir registry" for o in outcomes)
    m.rebuild(ledger, [moved], apply=True)
    assert moved.resolve() in ledger.output_dirs("train")
    assert _ids(r.find_runs(ledger)) == {a.folder_id}


# --- filters --------------------------------------------------------------------------------


@pytest.fixture
def three(ledger, tmp_path):
    _, fav = _run(ledger, tmp_path, labels=["favorite", "sweep1"], learning_rate=0.1)
    _, trash = _run(ledger, tmp_path, labels=["trash", "sweep1"], learning_rate=0.5)
    _, plain = _run(ledger, tmp_path, trainer_target=MiningGoldTrainer._target_, alpha=0.7,
                    learning_rate=1.0)
    return fav.folder_id, trash.folder_id, plain.folder_id


def _select(ledger, invert=False, **kwargs):
    return _ids(r.find_runs(ledger, r.RunFilter(**kwargs), invert=invert))


def test_label_filters(ledger, three):
    fav, trash, plain = three
    assert _select(ledger, every_labels=["favorite", "sweep1"]) == {fav}
    assert _select(ledger, every_labels=["favorite", "trash"]) == set()
    assert _select(ledger, any_labels=["favorite", "trash"]) == {fav, trash}
    assert _select(ledger, no_labels=["trash"]) == {fav, plain}
    assert _select(ledger, any_labels=["sweep1"], no_labels=["trash"]) == {fav}


def test_invert(ledger, three):
    fav, trash, plain = three
    assert _select(ledger, invert=True, every_labels=["favorite"]) == {trash, plain}
    assert _select(ledger, invert=True) == set()


def test_invert_keeps_namespace_scope(ledger, tmp_path, three):
    _run(ledger, tmp_path, namespace="evaluate", parent="eval")
    fav, trash, plain = three
    assert _select(ledger, invert=True, namespaces=["train"], every_labels=["favorite"]) == {
        trash, plain}


def test_target_and_version_filter(ledger, three):
    fav, trash, plain = three
    assert _select(ledger, targets=["MiningGoldTrainer"]) == {plain}
    assert _select(ledger, targets=["Trainer"]) == {fav, trash}
    assert _select(ledger, targets=["Trainer"], versions=["1"]) == {fav, trash}
    assert _select(ledger, targets=["Trainer"], versions=["2"]) == set()
    assert _select(ledger, targets=["Method"]) == {fav, trash, plain}


def test_target_filter_matches_current_config_only(ledger, tmp_path, bumped):
    _, entry = _run(ledger, tmp_path)
    bumped()
    m.upgrade(ledger, apply=True)
    assert _select(ledger, targets=["Trainer"], versions=["1"]) == set()
    assert _select(ledger, targets=["Trainer"], versions=["2"]) == {entry.folder_id}


def test_where_value_list_and_glob(ledger, three):
    fav, trash, plain = three
    assert _select(ledger, where=[r.parse_where("Method.trainer.learning_rate=0.1,0.5")]) == {
        fav, trash}
    assert _select(ledger, where=[r.parse_where("*.alpha=0.7")]) == {plain}
    assert _select(ledger, where=[r.parse_where("*.nope=1")]) == set()


def test_where_range(ledger, three):
    fav, trash, plain = three
    assert _select(ledger, where=[r.parse_where("*.learning_rate=0.2:1")]) == {trash, plain}
    assert _select(ledger, where=[r.parse_where("*.learning_rate=:0.5")]) == {fav, trash}
    assert _select(ledger, where=[r.parse_where("*.learning_rate=0.5:")]) == {trash, plain}
    # Non-numeric values never match a range.
    assert _select(ledger, where=[r.parse_where("*.name=0:")]) == set()


def test_where_and(ledger, three):
    fav, trash, plain = three
    assert _select(ledger, where=[r.parse_where("*.learning_rate=0:0.6"),
                                  r.parse_where("*.seed=0")]) == {fav, trash}


def test_parse_where():
    assert r.parse_where("k=1,2") == r.Where("k", values=("1", "2"))
    assert r.parse_where("k=1:2") == r.Where("k", low=1.0, high=2.0)
    assert r.parse_where("k=-1e-3:") == r.Where("k", low=-0.001)
    assert r.parse_where("k=a:b") == r.Where("k", values=("a:b",))
    assert r.parse_where("k=") == r.Where("k", values=("",))
    with pytest.raises(ValueError):
        r.parse_where("novalue")


def test_parse_date():
    assert r.parse_date("2026-12-04") == datetime(2026, 12, 4, tzinfo=timezone.utc)
    assert r.parse_date("2026-12-04", end=True) == datetime(2026, 12, 5, tzinfo=timezone.utc)
    assert r.parse_date("2026-12-04T10:00", end=True) == datetime(2026, 12, 4, 10,
                                                                  tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        r.parse_date("yesterday")


def _set_created(folder, value):
    manifest = _manifest(folder)
    if value is None:
        manifest.pop("created")
    else:
        manifest["created"] = value
    (folder / RUN_MANIFEST_FILENAME).write_text(json.dumps(manifest))


def test_date_filter(ledger, tmp_path):
    old, a = _run(ledger, tmp_path)
    new, b = _run(ledger, tmp_path, seed=1)
    _set_created(old, "2026-01-01T12:00:00+00:00")
    _set_created(new, "2026-06-01T12:00:00+00:00")
    assert _select(ledger, since=r.parse_date("2026-03-01")) == {b.folder_id}
    assert _select(ledger, until=r.parse_date("2026-01-01", end=True)) == {a.folder_id}
    assert _select(ledger, since=r.parse_date("2026-01-01"),
                   until=r.parse_date("2026-06-01", end=True)) == {a.folder_id, b.folder_id}


def test_date_falls_back_to_index_entries_then_sidecars(ledger, tmp_path):
    folder, a = _run(ledger, tmp_path)
    _set_created(folder, None)
    (run,) = r.find_runs(ledger)
    assert run.created_at() is not None
    stamp = json.loads(ledger.versions("train").folder_entries(a.folder_id)[0].path.read_text())
    assert run.created_at() <= r.parse_date(stamp["created"])

    config = {"thing": {"_target_": "builtins.dict", "x": 1}}
    raw, entry = ledger.resolve_output_folder("raw", tmp_path / "raw", config)
    _set_created(raw, None)
    (run,) = r.find_runs(ledger, r.RunFilter(namespaces=["raw"]))
    sidecar = json.loads(ledger.sidecar_path("raw", entry.hash).read_text())
    assert run.created_at() == r.parse_date(sidecar["created"])


# --- label --------------------------------------------------------------------------------


def test_label_dry_run_then_apply(ledger, tmp_path):
    folder, _ = _run(ledger, tmp_path)
    (outcome,) = r.label_runs(ledger, r.RunFilter(), add=["favorite"])
    assert outcome.status == r.WOULD_LABEL and outcome.detail == "+favorite"
    assert _manifest(folder)["labels"] == []
    (outcome,) = r.label_runs(ledger, r.RunFilter(), add=["favorite"], apply=True)
    assert outcome.status == r.LABELED
    assert _manifest(folder)["labels"] == ["favorite"]


def test_label_warns_on_present_and_absent(ledger, tmp_path):
    folder, _ = _run(ledger, tmp_path, labels=["a"])
    with pytest.warns(LabelWarning) as caught:
        (outcome,) = r.label_runs(ledger, r.RunFilter(), add=["a", "b"], remove=["c"],
                                  apply=True)
    assert sorted(str(w.message).split(" label ")[-1] for w in caught) == [
        "'a'; left as is", "'c'; left as is"]
    assert outcome.status == r.LABELED
    assert _manifest(folder)["labels"] == ["a", "b"]
    with pytest.warns(LabelWarning):
        (outcome,) = r.label_runs(ledger, r.RunFilter(), add=["a"], apply=True)
    assert outcome.status == r.UNCHANGED


def test_label_remove(ledger, tmp_path):
    folder, _ = _run(ledger, tmp_path, labels=["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r.label_runs(ledger, r.RunFilter(), remove=["a"], apply=True)
    assert _manifest(folder)["labels"] == ["b"]


def test_label_arguments_are_checked(ledger):
    with pytest.raises(ValueError, match="nothing to do"):
        r.label_runs(ledger, r.RunFilter())
    with pytest.raises(ValueError, match="both added and removed"):
        r.label_runs(ledger, r.RunFilter(), add=["a"], remove=["a"])
    with pytest.raises(ValueError, match="invalid run label"):
        r.label_runs(ledger, r.RunFilter(), add=["a,b"])


def test_label_does_not_touch_the_index(ledger, tmp_path):
    _, entry = _run(ledger, tmp_path)
    before = [(e.status, e.path) for e in ledger.versions("train").folder_entries(entry.folder_id)]
    r.label_runs(ledger, r.RunFilter(), add=["trash"], apply=True)
    after = [(e.status, e.path) for e in ledger.versions("train").folder_entries(entry.folder_id)]
    assert before == after and all(status == FRESH for status, _ in after)


# --- delete -------------------------------------------------------------------------------


def test_delete_keep_favorites(ledger, tmp_path, three):
    fav, trash, plain = three
    outcomes = r.delete_runs(ledger, r.RunFilter(every_labels=["favorite"]), invert=True)
    assert {o.folder_id for o in outcomes} == {trash, plain}
    assert all(o.status == r.WOULD_DELETE for o in outcomes)
    assert len(r.find_runs(ledger)) == 3

    r.delete_runs(ledger, r.RunFilter(every_labels=["favorite"]), invert=True, apply=True)
    assert _ids(r.find_runs(ledger)) == {fav}
    for folder_id in (trash, plain):
        assert ledger.versions("train").folder_entries(folder_id) == []
        assert not (tmp_path / "out" / folder_id).exists()
    sidecars = [json.loads(p.read_text())["folder_id"]
                for p in ledger.namespace_dir("train").glob("??/*.json")]
    assert sidecars == [fav]


def test_deleted_config_gets_a_new_folder(ledger, tmp_path):
    _, entry = _run(ledger, tmp_path)
    r.delete_runs(ledger, r.RunFilter(), apply=True)
    _, again = _run(ledger, tmp_path)
    assert again.folder_id != entry.folder_id


# --- CLI ----------------------------------------------------------------------------------


def test_cli_runs_lists_folders_and_json(ledger, tmp_path, three, capsys):
    fav, trash, plain = three
    assert _cli(ledger, "runs", "--every-label", "favorite") == 0
    assert capsys.readouterr().out.strip() == str((tmp_path / "out" / fav).resolve())
    assert _cli(ledger, "runs", "--any-label", "favorite", "--any-label", "trash",
                "--where", "*.learning_rate=0.3:", "--json") == 0
    (payload,) = json.loads(capsys.readouterr().out)
    assert payload["folder_id"] == trash
    assert payload["labels"] == ["sweep1", "trash"]
    assert payload["config"]["Method.trainer.learning_rate"] == "0.5"


def test_cli_label(ledger, tmp_path, three, capsys):
    fav, trash, plain = three
    assert _cli(ledger, "label", "--target", "MiningGoldTrainer", "--add", "favorite") == 0
    out = capsys.readouterr().out
    assert f"WOULD-LABEL   train/{plain}" in out and "Dry run" in out
    assert _cli(ledger, "label", "--target", "MiningGoldTrainer", "--add", "favorite",
                "--apply") == 0
    capsys.readouterr()
    assert _cli(ledger, "label", "--every-label", "favorite", "--add", "favorite",
                "--remove", "sweep1", "--apply") == 0
    captured = capsys.readouterr()
    assert captured.err.count("warning:") == 3  # 2x already favorite, 1x no sweep1 on plain
    assert _manifest(tmp_path / "out" / fav)["labels"] == ["favorite"]


def test_cli_errors_exit_2(ledger, capsys):
    assert _cli(ledger, "runs", "--where", "nope") == 2
    assert "--where expects" in capsys.readouterr().err
    assert _cli(ledger, "label", "--add", "bad,label") == 2
    assert _cli(ledger, "runs", "--since", "someday") == 2


def test_cli_delete_prompts(ledger, tmp_path, three, monkeypatch, capsys):
    fav, trash, plain = three
    assert _cli(ledger, "delete", "--every-label", "trash") == 0
    assert "WOULD-DELETE" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert _cli(ledger, "delete", "--every-label", "trash", "--apply") == 1
    assert "Aborted" in capsys.readouterr().out
    assert (tmp_path / "out" / trash).exists()

    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "y")
    assert _cli(ledger, "delete", "--every-label", "trash", "--apply") == 0
    assert asked == ["Delete 1 run(s)? [y/N] "]
    assert not (tmp_path / "out" / trash).exists()

    def no_input(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_input)
    assert _cli(ledger, "delete", "--no-label", "favorite", "--apply") == 1
    assert _cli(ledger, "delete", "--no-label", "favorite", "--apply", "--yes") == 0
    assert _ids(r.find_runs(ledger)) == {fav}


def test_cli_purge_stale_prompts(ledger, tmp_path, bumped, monkeypatch):
    folder, _ = _run(ledger, tmp_path)
    bumped()
    m.mark_stale(ledger, apply=True)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert _cli(ledger, "purge-stale", "--apply") == 1
    assert folder.exists()


def test_cli_sweep_needs_one_namespace(ledger, capsys):
    assert _cli(ledger, "runs", "--sweep", "s") == 2
    assert "exactly one --namespace" in capsys.readouterr().err


def test_sweep_filter(ledger, tmp_path):
    pytest.importorskip("hydra")
    from config_ledger.hydra import sweeps
    from tests.test_sweeps import GRID, _compose, _driver_config

    sweeps.write_sweep_manifest(ledger, "train", _driver_config(), GRID, _compose)
    in_sweep = {_run(ledger, tmp_path, learning_rate=lr)[1].folder_id for lr in (0.1, 0.2)}
    _, other = _run(ledger, tmp_path, learning_rate=0.9)
    assert sweeps.sweep_folder_ids(ledger, "train", "lr_sweep") == in_sweep
    assert _cli(ledger, "label", "--namespace", "train", "--sweep", "lr_sweep", "--add", "s",
                "--apply") == 0
    assert _select(ledger, every_labels=["s"]) == in_sweep
    assert _cli(ledger, "runs", "--namespace", "train", "--sweep", "missing") == 2


def test_ledger_with_no_runs(tmp_path):
    assert r.find_runs(Ledger(tmp_path / "nothing")) == []
