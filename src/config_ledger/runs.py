"""Search, label and delete runs by filter.

Three actions, each over the runs a :class:`RunFilter` selects (or, with ``invert``, the runs
in scope it does *not* select):

* :func:`find_runs`: list them.
* :func:`label_runs`: add and/or remove labels (``favorite``, ``trash``, anything valid per
  :func:`~config_ledger.store.validate_label`). A label already present (on add) or absent (on
  remove) raises a :class:`~config_ledger.store.LabelWarning` and is skipped.
* :func:`delete_runs`: delete each run's output folder, sidecars and index entries, like
  ``purge-stale`` (:func:`config_ledger.maintenance._purge`). Sweep CSVs are history and stay.
  Runs of *other* namespaces that consumed a deleted run's outputs are not tracked by the
  ledger and are left alone.

Labels live in each run's ``run_manifest.json`` and never touch the version index, so they do
not interact with ``fresh`` / ``stale`` / ``migrated``.

**Which runs exist.** The ledger has no list of output folders, so runs are found by listing
the parent dirs a namespace created folders in: those recorded by
:meth:`~config_ledger.store.Ledger.register_output_dir` plus the parent dirs of every
``output_folder`` in the version index (for namespaces older than the registry). A folder is a
run of the namespace if its ``run_manifest.json`` names that namespace and its own folder id.
Passing ``roots`` instead walks those directories recursively, like ``rebuild``.

**Scope vs. criteria.** Namespaces and roots are the scope: ``invert`` negates the criteria
(labels, classes, values, dates, sweep) only within it.

Status (2026-12-04): introduced (issue #7).
"""

from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

from config_ledger._files import read_json
from config_ledger.identity import version_nodes
from config_ledger.maintenance import Outcome, Selection, _purge
from config_ledger.store import (
    RUN_MANIFEST_FILENAME,
    LabelWarning,
    Ledger,
    update_run_manifest,
    validate_labels,
    warn_labels,
)
from config_ledger.versions import VERSIONS_DIRNAME

__all__ = [
    "LabelWarning",
    "RunFilter",
    "RunInfo",
    "Where",
    "delete_runs",
    "find_runs",
    "label_runs",
    "parse_date",
    "parse_where",
    "run_namespaces",
]

# Outcome statuses.
WOULD_LABEL = "WOULD-LABEL"
LABELED = "LABELED"
UNCHANGED = "UNCHANGED"
WOULD_DELETE = "WOULD-DELETE"
DELETED = "DELETED"

_NUMBER = r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?"
_RANGE_RE = re.compile(rf"(?P<lo>{_NUMBER})?:(?P<hi>{_NUMBER})?")


@dataclass(frozen=True)
class Where:
    """One value criterion on the run's current row. ``key`` is a flat row key
    (``Trainer.learning_rate``) or an ``fnmatch`` glob (``*.learning_rate``); the run matches
    if *any* matching key's value is in ``values`` (compared as the stored string) or, for a
    range, is a number in ``[low, high]`` (either end open when None)."""

    key: str
    values: tuple[str, ...] = ()
    low: float | None = None
    high: float | None = None

    @property
    def is_range(self) -> bool:
        return not self.values

    def matches(self, row: Mapping[str, str]) -> bool:
        keys = [k for k in row if fnmatch.fnmatchcase(k, self.key)]
        return any(self._value_matches(row[k]) for k in keys)

    def _value_matches(self, value: str) -> bool:
        if not self.is_range:
            return value in self.values
        try:
            number = float(value)
        except ValueError:
            return False
        return ((self.low is None or number >= self.low)
                and (self.high is None or number <= self.high))

    def to_json(self) -> dict[str, Any]:
        if self.is_range:
            return {"key": self.key, "low": self.low, "high": self.high}
        return {"key": self.key, "values": list(self.values)}


def parse_where(text: str) -> Where:
    """``KEY=v1,v2,...`` (a value list) or ``KEY=lo:hi`` (numeric, inclusive, either end may be
    left out). A value counts as a range only if both sides are numbers or empty."""
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise ValueError(f"--where expects KEY=VALUES or KEY=LO:HI, got {text!r}")
    match = _RANGE_RE.fullmatch(value)
    if match and (match["lo"] or match["hi"]):
        low = float(match["lo"]) if match["lo"] else None
        high = float(match["hi"]) if match["hi"] else None
        return Where(key, low=low, high=high)
    return Where(key, values=tuple(value.split(",")))


def parse_date(text: str, end: bool = False) -> datetime:
    """An ISO date or datetime as an aware UTC datetime (naive means UTC). A bare date is the
    start of that day, or with ``end`` the start of the next (an exclusive upper bound)."""
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"not an ISO date or datetime: {text!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    if end and "T" not in text and " " not in text and parsed.time() == time(0):
        parsed += timedelta(days=1)
    return parsed


@dataclass(frozen=True)
class RunFilter:
    """Which runs an action applies to. Criteria are ANDed; an empty filter selects every run
    in scope. Built from plain values so that it can later be read from a JSON file.

    * ``namespaces``: scope (default: every namespace with runs).
    * ``every_labels`` / ``any_labels`` / ``no_labels``: the run has all / at least one / none.
    * ``targets`` / ``versions``: the run's *current* config uses one of these classes (at one
      of these versions), matched like :class:`~config_ledger.maintenance.Selection`. An
      upgraded run matches its live version only, not the version it was upgraded from.
    * ``where``: value criteria (:class:`Where`).
    * ``since`` / ``until``: the run's creation time is in ``[since, until)``.
    * ``sweep_folder_ids``: the run is in this set (a Hydra sweep's folder ids; see
      :func:`config_ledger.hydra.sweeps.sweep_folder_ids`).
    """

    namespaces: Sequence[str] = ()
    every_labels: Sequence[str] = ()
    any_labels: Sequence[str] = ()
    no_labels: Sequence[str] = ()
    targets: Sequence[str] = ()
    versions: Sequence[str] = ()
    where: Sequence[Where] = ()
    since: datetime | None = None
    until: datetime | None = None
    sweep_folder_ids: Collection[str] | None = None

    def __post_init__(self) -> None:
        for labels in (self.every_labels, self.any_labels, self.no_labels):
            validate_labels(labels)

    def matches(self, run: RunInfo) -> bool:
        labels = set(run.labels)
        if not labels.issuperset(self.every_labels):
            return False
        if self.any_labels and not labels.intersection(self.any_labels):
            return False
        if labels.intersection(self.no_labels):
            return False
        if self.targets or self.versions:
            selection = Selection(targets=self.targets, versions=self.versions)
            nodes = version_nodes(run.row)
            if not any(selection.matches(target, chain) for target, chain in nodes):
                return False
        if not all(where.matches(run.row) for where in self.where):
            return False
        if self.since is not None or self.until is not None:
            created = run.created_at()
            if created is None:
                return False
            if self.since is not None and created < self.since:
                return False
            if self.until is not None and created >= self.until:
                return False
        return self.sweep_folder_ids is None or run.folder_id in self.sweep_folder_ids

    def to_json(self) -> dict[str, Any]:
        """Plain JSON values; :meth:`from_json` reads it back to an equal filter."""
        def date(value: datetime | None) -> str | None:
            return None if value is None else value.isoformat()

        return {"namespaces": list(self.namespaces), "every_labels": list(self.every_labels),
                "any_labels": list(self.any_labels), "no_labels": list(self.no_labels),
                "targets": list(self.targets), "versions": list(self.versions),
                "where": [w.to_json() for w in self.where],
                "since": date(self.since), "until": date(self.until),
                "sweep_folder_ids": (None if self.sweep_folder_ids is None
                                     else sorted(self.sweep_folder_ids))}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RunFilter:
        """A filter from :meth:`to_json` output, or from hand-written JSON: every key is
        optional, a ``where`` item may also be a ``KEY=...`` string (:func:`parse_where`), and
        ``since`` / ``until`` are ISO strings read like the CLI's (a bare ``until`` date
        includes that day). Unknown keys raise ``ValueError``."""
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown run filter key(s): {', '.join(sorted(unknown))}")

        def strings(key: str) -> tuple[str, ...]:
            value = data.get(key) or ()
            if isinstance(value, str) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"run filter {key!r} must be a list of strings")
            return tuple(value)

        def where(item: Any) -> Where:
            if isinstance(item, str):
                return parse_where(item)
            if not isinstance(item, Mapping) or not isinstance(item.get("key"), str):
                raise ValueError(f"run filter 'where' item must be KEY=... or an object with "
                                 f"a 'key', got {item!r}")
            if "values" in item:
                return Where(item["key"], values=tuple(str(v) for v in item["values"]))
            low, high = item.get("low"), item.get("high")
            return Where(item["key"], low=None if low is None else float(low),
                         high=None if high is None else float(high))

        def date(key: str, end: bool = False) -> datetime | None:
            value = data.get(key)
            return parse_date(value, end=end) if value else None

        sweep_ids = data.get("sweep_folder_ids")
        return cls(namespaces=strings("namespaces"), every_labels=strings("every_labels"),
                   any_labels=strings("any_labels"), no_labels=strings("no_labels"),
                   targets=strings("targets"), versions=strings("versions"),
                   where=tuple(where(item) for item in data.get("where") or ()),
                   since=date("since"), until=date("until", end=True),
                   sweep_folder_ids=None if sweep_ids is None else frozenset(sweep_ids))


@dataclass
class RunInfo:
    """One run found under a namespace: its folder and current manifest contents."""

    namespace: str
    folder_id: str
    output_folder: Path
    labels: list[str]
    row: dict[str, str]
    config_hashes: list[str]
    created: str | None
    _fallback_created: Callable[[], str | None] | None = field(default=None, repr=False)

    def created_at(self) -> datetime | None:
        """``created`` from the run manifest; for runs older than that field, the earliest
        ``created`` of its version index entries, else of its sidecars (both are rewritten by
        ``rebuild``, so this is approximate)."""
        if self.created is None and self._fallback_created is not None:
            self.created = self._fallback_created()
            self._fallback_created = None
        if not self.created:
            return None
        return parse_date(self.created)

    def to_json(self) -> dict[str, Any]:
        created = self.created_at()
        return {"namespace": self.namespace, "folder_id": self.folder_id,
                "output_folder": str(self.output_folder), "labels": list(self.labels),
                "created": None if created is None else created.isoformat(),
                "config_hashes": list(self.config_hashes), "config": dict(self.row)}


def run_namespaces(ledger: Ledger) -> list[str]:
    """Namespaces under the ledger root that have a version index or an output dir registry."""
    root = ledger.root
    if not root.is_dir():
        return []
    return sorted(name for name in os.listdir(root)
                  if (root / name / VERSIONS_DIRNAME).is_dir()
                  or ledger.output_dirs_dir(name).is_dir())


def _candidate_folders(ledger: Ledger, namespace: str,
                       roots: Sequence[str | os.PathLike[str]]) -> Iterator[Path]:
    if roots:
        for root in roots:
            for dirpath, _dirnames, filenames in os.walk(root):
                if RUN_MANIFEST_FILENAME in filenames:
                    yield Path(dirpath)
        return
    yield from _listed_folders(ledger, namespace)


def _listed_folders(ledger: Ledger, namespace: str) -> list[Path]:
    parents = set(ledger.output_dirs(namespace))
    parents.update(Path(e.output_folder).parent
                   for e in ledger.versions(namespace).entries() if e.output_folder)
    folders: list[Path] = []
    for parent in sorted(parents):
        try:
            names = sorted(os.listdir(parent))
        except (FileNotFoundError, NotADirectoryError):
            continue
        folders.extend(parent / name for name in names)
    return folders


def _earliest_created(ledger: Ledger, namespace: str, folder_id: str,
                      hashes: Sequence[str]) -> str | None:
    stamps = []
    for entry in ledger.versions(namespace).folder_entries(folder_id):
        stamps.append((read_json(entry.path) or {}).get("created"))
    if not any(stamps):
        stamps = [(read_json(ledger.sidecar_path(namespace, h)) or {}).get("created")
                  for h in hashes]
    stamps = [s for s in stamps if s]
    return min(stamps, key=parse_date) if stamps else None


def iter_runs(ledger: Ledger, namespaces: Sequence[str] = (),
              roots: Sequence[str | os.PathLike[str]] = (),
              progress: Callable[[int, int | None], None] | None = None) -> Iterator[RunInfo]:
    """Every run in scope, sorted by namespace, then by where it was found.

    ``progress(done, total)``, if given, is called as candidate folders are examined: ``done``
    counts those examined so far, ``total`` is how many there are, or None when that is not
    known up front (with ``roots``, which are walked lazily). The first call is ``(0, total)``,
    the last has ``done == total`` when it is known.
    """
    scope = list(namespaces) or run_namespaces(ledger)
    listed: dict[str, list[Path]] = {}
    total: int | None = None
    if not roots:  # a listing is cheap, and makes the total known
        listed = {namespace: _listed_folders(ledger, namespace) for namespace in scope}
        total = sum(len(folders) for folders in listed.values())
    done = 0
    if progress:
        progress(0, total)
    for namespace in scope:
        seen: set[str] = set()
        candidates = listed[namespace] if namespace in listed else \
            _candidate_folders(ledger, namespace, roots)
        for folder in candidates:
            done += 1
            if progress:
                progress(done, total)
            try:
                manifest = read_json(folder / RUN_MANIFEST_FILENAME)
            except (ValueError, NotADirectoryError):
                continue
            if (not manifest or manifest.get("namespace") != namespace
                    or manifest.get("folder_id") != folder.name or folder.name in seen):
                continue
            seen.add(folder.name)
            hashes = list(manifest.get("config_hashes", []))
            folder_id = folder.name

            def fallback(folder_id: str = folder_id, hashes: list[str] = hashes,
                         namespace: str = namespace) -> str | None:
                return _earliest_created(ledger, namespace, folder_id, hashes)

            yield RunInfo(namespace=namespace, folder_id=folder_id,
                          output_folder=folder.resolve(),
                          labels=list(manifest.get("labels", [])),
                          row=dict(manifest.get("config", {})), config_hashes=hashes,
                          created=manifest.get("created"), _fallback_created=fallback)


def find_runs(ledger: Ledger, run_filter: RunFilter = RunFilter(), invert: bool = False,
              roots: Sequence[str | os.PathLike[str]] = ()) -> list[RunInfo]:
    """The runs in scope that ``run_filter`` selects (with ``invert``: does not select)."""
    return [run for run in iter_runs(ledger, run_filter.namespaces, roots)
            if run_filter.matches(run) != invert]


def label_runs(ledger: Ledger, run_filter: RunFilter, add: Iterable[str] = (),
               remove: Iterable[str] = (), invert: bool = False, apply: bool = False,
               roots: Sequence[str | os.PathLike[str]] = ()) -> list[Outcome]:
    """Add ``add`` and remove ``remove`` on every selected run. Dry run unless ``apply``.

    A label already present (add) or absent (remove) raises a
    :class:`~config_ledger.store.LabelWarning` and is skipped; a run with nothing left to
    change is ``UNCHANGED``."""
    add, remove = validate_labels(add), validate_labels(remove)
    if not add and not remove:
        raise ValueError("nothing to do: give labels to add and/or remove")
    if both := sorted(set(add) & set(remove)):
        raise ValueError(f"label(s) both added and removed: {', '.join(both)}")
    return [_label_run(run, add, remove, apply)
            for run in find_runs(ledger, run_filter, invert, roots)]


def _label_run(run: RunInfo, add: list[str], remove: list[str], apply: bool) -> Outcome:
    result: dict[str, list[str]] = {}

    def mutate(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
        if manifest is None:  # deleted meanwhile
            result.update(gone=[])
            return None
        current = set(manifest.get("labels", []))
        result.update(added=[x for x in add if x not in current],
                      removed=[x for x in remove if x in current],
                      present=[x for x in add if x in current],
                      absent=[x for x in remove if x not in current])
        if not apply or not (result["added"] or result["removed"]):
            return None
        manifest["labels"] = sorted((current | set(add)) - set(remove))
        return manifest

    update_run_manifest(run.output_folder / RUN_MANIFEST_FILENAME, mutate)
    if "gone" in result:
        return Outcome(UNCHANGED, run.namespace, run.folder_id, str(run.output_folder),
                       "run manifest vanished")
    warn_labels(run.output_folder, result["present"], present=True)
    warn_labels(run.output_folder, result["absent"], present=False)
    changes = [f"+{x}" for x in result["added"]] + [f"-{x}" for x in result["removed"]]
    status = (LABELED if apply else WOULD_LABEL) if changes else UNCHANGED
    notes = ([f"already has: {', '.join(result['present'])}"] if result["present"] else []) \
        + ([f"does not have: {', '.join(result['absent'])}"] if result["absent"] else [])
    return Outcome(status, run.namespace, run.folder_id, str(run.output_folder),
                   "  ".join([" ".join(changes), *notes]).strip())


def delete_runs(ledger: Ledger, run_filter: RunFilter, invert: bool = False,
                apply: bool = False, roots: Sequence[str | os.PathLike[str]] = ()
                ) -> list[Outcome]:
    """Delete every selected run: sidecars, output folder, index entries (in that order, so an
    interrupted delete is finished by ``purge-stale``/``rebuild`` or a re-run). Dry run unless
    ``apply``. Sweep CSVs stay."""
    outcomes = []
    for run in find_runs(ledger, run_filter, invert, roots):
        detail = ""
        if apply:
            index = ledger.versions(run.namespace)
            detail = _purge(ledger, index, run.folder_id, index.folder_entries(run.folder_id),
                            str(run.output_folder))
        outcomes.append(Outcome(DELETED if apply else WOULD_DELETE, run.namespace, run.folder_id,
                                str(run.output_folder), detail))
    return outcomes
