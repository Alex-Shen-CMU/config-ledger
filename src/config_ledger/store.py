"""The ledger: a lock-free, database-free map from config identity to output folder.

Layout, one small JSON sidecar per identity::

    <root>/<namespace>/<hash[:2]>/<hash>.json
        {"folder_id": "<uuid4>", "namespace": ..., "hash": ...,
         "config": {<materialized row>}, "tree": {<materialized tree>}, "created": ...}

inside every output folder, a reverse index ``run_manifest.json``::

    {"folder_id": ..., "namespace": ..., "config_hashes": [<oldest>, ..., <latest>],
     "configs": {<hash>: {"config": {<row>}, "tree": {<tree>}}, ...},
     "config": {<latest row>}, "tree": {<latest tree>}, "labels": [...],
     "created": ..., "updated": ...}

listing every hash that resolves to the folder with the row and tree it was registered with,
so the whole ledger (sidecars and version index) can be rebuilt by walking the outputs
(``config-ledger rebuild``, :func:`config_ledger.maintenance.rebuild`); and, per namespace,
the version index (:mod:`config_ledger.versions`) and the parent directories its output folders
were created in::

    <root>/<namespace>/_output_dirs/<xxh3 of the path>.json   {"path": <absolute dir>, ...}

so the runs of a namespace can be listed (:mod:`config_ledger.runs`) without knowing the
output roots: one directory listing per parent dir. Insert-only and claimed with ``os.link()``
like sidecars; a dir that no longer exists is skipped when listing.

The run manifest also holds the run's ``labels`` (free-form tags such as ``favorite``; see
:func:`validate_label`) and ``created``, written once with the manifest and never changed, so
it survives ``rebuild``. Labels never touch the sidecars or the version index.

Why files and ``os.link()`` rather than SQLite/LMDB: the ledger lives on the same NFS export
the jobs write to, and both of those rely on POSIX byte-range locks / mmap that are
unreliable there. Sidecars need only *insert-if-absent, never update*, and an atomic
``os.link()`` gives exactly that without a lock file: two Slurm array tasks that miss on the
same identity simultaneously each write a temp file and race to link it; the loser reads the
winner's record and adopts its folder id. (Version index statuses change by ``os.rename``.)

Folder ids are opaque uuids, not the hash. That is what makes migration cheap: after a
version bump, ``config-ledger upgrade`` registers the *new* hash against the folder that
already holds the results instead of moving anything, so one folder can legitimately be
reachable by several hashes.

A sidecar means "this identity owns this folder", **never** "the run finished". Completion
must be judged from the artifacts the run writes.

Every materialized value is hashed, so a hit cannot disagree with the current
config: the defaults-excluded policy and its drift verification were removed.

Status (2026-09-10): ported from an internal project as a class with an
explicit root. 2026-10-17: full-value identity only, stored trees, version index.
2026-10-18: the run manifest keeps the row and tree of every hash, not only the latest.
2026-10-18: busy run manifest replaces on NFS are retried.
2026-12-04: run labels, ``created`` and the per-namespace output dir registry.
"""

from __future__ import annotations

import os
import random
import re
import time
import uuid
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import xxhash

from config_ledger._files import claim_file, is_busy, read_json, utcnow, write_json_atomic
from config_ledger.identity import Identity, Row, compute_identity
from config_ledger.versions import VersionIndex, version_check_skipped

__all__ = ["RUN_LABELS_KEY", "RUN_MANIFEST_FILENAME", "Entry", "LabelWarning", "Ledger",
           "claim_file", "update_run_manifest", "validate_label"]

RUN_MANIFEST_FILENAME = "run_manifest.json"
OUTPUT_DIRS_DIRNAME = "_output_dirs"
# Top-level config key whose labels `resolve_output_folder` attaches to the run. A loose
# top-level key, so invisible to identity.
RUN_LABELS_KEY = "run_labels"
_LABEL_RE = re.compile(r"[A-Za-z0-9_\- ]+")
# Retries of a busy run manifest replace (see `Ledger.write_run_manifest`); with jittered
# exponential backoff capped at 1 s these span roughly 15 s in the worst case.
RUN_MANIFEST_ATTEMPTS = 20


@dataclass(frozen=True)
class Entry:
    """One resolved ledger record."""

    namespace: str
    hash: str
    folder_id: str
    materialized: Row
    created: str


class LabelWarning(UserWarning):
    """A label to add is already on a run, or a label to remove is already absent."""


def validate_label(label: Any) -> str:
    """``label`` if it is a valid run label: letters, digits, ``_``, ``-`` and inner spaces."""
    if not isinstance(label, str) or not _LABEL_RE.fullmatch(label) or label != label.strip():
        raise ValueError(f"invalid run label {label!r}: use letters, digits, '_', '-' and spaces "
                         "(not leading or trailing)")
    return label


def validate_labels(labels: Iterable[Any]) -> list[str]:
    """Validated, deduplicated, in first-seen order. A single string is one label."""
    if isinstance(labels, str):
        labels = [labels]
    return list(dict.fromkeys(validate_label(label) for label in labels))


def config_run_labels(config: Any) -> list[str]:
    """The ``run_labels`` top-level key of a mapping config (dict, ``DictConfig``), else []."""
    if not isinstance(config, Mapping) or RUN_LABELS_KEY not in config:
        return []
    value = config[RUN_LABELS_KEY]
    if value is None:
        return []
    if not isinstance(value, str) and not isinstance(value, Iterable):
        raise ValueError(f"`{RUN_LABELS_KEY}` must be a list of labels, got {value!r}")
    return validate_labels(value)


def update_run_manifest(path: str | os.PathLike[str],
                        mutate: Callable[[dict[str, Any] | None], dict[str, Any] | None]
                        ) -> dict[str, Any] | None:
    """Read-modify-write ``path`` (a run manifest) with busy retries.

    ``mutate`` gets the current manifest (None if absent) and returns the manifest to write,
    or None to write nothing. It is called again on every retry, after a fresh read, so it must
    not have side effects beyond its return value. Returns what was written (or None).

    On NFS concurrent replaces can fail as busy (seen on a real cluster); each retry re-reads.
    This is still a read-modify-write: two writers changing *different* things in the same
    instant can lose one update.
    """
    path = Path(path)
    for attempt in range(RUN_MANIFEST_ATTEMPTS):
        manifest = mutate(read_json(path))
        if manifest is None:
            return None
        try:
            write_json_atomic(path, manifest)
            return manifest
        except OSError as error:
            if not is_busy(error) or attempt == RUN_MANIFEST_ATTEMPTS - 1:
                raise
        time.sleep(random.uniform(0.5, 1.0) * min(1.0, 0.02 * 2**attempt))
    raise AssertionError("unreachable")


def warn_labels(output_folder: str | os.PathLike[str], labels: Iterable[str],
                present: bool) -> None:
    for label in labels:
        what = "already has" if present else "does not have"
        warnings.warn(f"run {output_folder} {what} label {label!r}; left as is",
                      LabelWarning, stacklevel=3)


class Ledger:
    """Identity -> folder map rooted at one directory, split into namespaces.

    A *namespace* is typically the name of the script that produces the outputs
    (``"train"``, ``"evaluate"``): the same config can legitimately own one folder per stage.
    Pass the namespace explicitly rather than deriving it from a job name that people
    override for cosmetic reasons (a lesson learned the hard way).
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    # --- paths ---------------------------------------------------------------------

    def namespace_dir(self, namespace: str) -> Path:
        return self.root / namespace

    def sidecar_path(self, namespace: str, hash_key: str) -> Path:
        """Two-character fanout keeps NFS directory listings fast as the ledger grows."""
        return self.namespace_dir(namespace) / hash_key[:2] / f"{hash_key}.json"

    def versions(self, namespace: str) -> VersionIndex:
        """The version index of ``namespace``."""
        return VersionIndex(self.root, namespace)

    def output_dirs_dir(self, namespace: str) -> Path:
        return self.namespace_dir(namespace) / OUTPUT_DIRS_DIRNAME

    # --- output dir registry ----------------------------------------------------------

    def register_output_dir(self, namespace: str, parent_dir: str | os.PathLike[str]) -> bool:
        """Record that ``namespace`` creates output folders in ``parent_dir``. Insert-only;
        True if it was new."""
        resolved = str(Path(parent_dir).resolve())
        path = (self.output_dirs_dir(namespace)
                / f"{xxhash.xxh3_128_hexdigest(resolved.encode('utf-8'))}.json")
        if path.exists():
            return False
        stored = claim_file(path, {"path": resolved, "namespace": namespace, "created": utcnow()})
        return stored.get("path") == resolved

    def output_dirs(self, namespace: str) -> list[Path]:
        """Every parent dir recorded for ``namespace`` (existing or not), sorted."""
        directory = self.output_dirs_dir(namespace)
        if not directory.is_dir():
            return []
        found = set()
        for name in os.listdir(directory):
            if name.endswith(".json") and ".tmp." not in name:
                stored = read_json(directory / name) or {}
                if stored.get("path"):
                    found.add(Path(stored["path"]))
        return sorted(found)

    # --- identity ------------------------------------------------------------------

    def identity(self, config: Any) -> Identity:
        return compute_identity(config)

    def check_configs(self, namespace: str, configs: Iterable[Any]) -> None:
        """Stale discovery for a whole batch of configs at once (a sweep): one
        :meth:`~config_ledger.versions.VersionIndex.check` over the union of every
        ``(class, version)`` any of them uses. Raises
        :class:`~config_ledger.versions.StaleRunsError` and friends."""
        keys: set[tuple[str, str]] = set()
        for config in configs:
            keys.update(self.identity(config).version_nodes())
        self.versions(namespace).check(keys)

    # --- lookups -------------------------------------------------------------------

    def _entry(self, namespace: str, stored: Mapping[str, Any]) -> Entry:
        return Entry(
            namespace=namespace,
            hash=str(stored["hash"]),
            folder_id=str(stored["folder_id"]),
            materialized=dict(stored.get("config", {})),
            created=str(stored.get("created", "")),
        )

    def find(self, namespace: str, identity: Identity) -> Entry | None:
        """Read-only lookup; None if this identity was never registered in ``namespace``."""
        stored = read_json(self.sidecar_path(namespace, identity.hash))
        return None if stored is None else self._entry(namespace, stored)

    def _payload(self, namespace: str, identity: Identity, folder_id: str) -> dict[str, Any]:
        return {
            "folder_id": folder_id,
            "namespace": namespace,
            "hash": identity.hash,
            "config": identity.materialized,
            "tree": identity.tree,
            "created": utcnow(),
        }

    def get_or_create(self, namespace: str, identity: Identity) -> Entry:
        """The folder owned by this identity, minting a fresh uuid4 if it is new."""
        return self.register(namespace, identity, str(uuid.uuid4()))

    def register(self, namespace: str, identity: Identity, folder_id: str) -> Entry:
        """Point ``identity`` at an *existing* folder (or a freshly minted id).

        Returns the entry actually stored, whose ``folder_id`` may differ from the one passed
        if another writer won the race or the identity was already registered.
        """
        existing = self.find(namespace, identity)
        if existing is not None:
            return existing
        stored = claim_file(self.sidecar_path(namespace, identity.hash),
                            self._payload(namespace, identity, folder_id))
        return self._entry(namespace, stored)

    # --- reverse index --------------------------------------------------------------

    def write_run_manifest(self, output_folder: str | os.PathLike[str], entry: Entry,
                           identity: Identity, labels: Iterable[str] = ()) -> Path:
        """Record, inside the output folder, its own id and every hash resolving to it, and add
        ``labels`` to the run's labels.

        Several hashes legitimately map to one folder once migrations accumulate, so an
        existing manifest is extended rather than overwritten. Each hash keeps the row and tree
        it was registered with (``configs``), so its sidecar can be rebuilt; the top-level row
        and tree are the latest registration's, so an upgrade starts from the newest one.
        ``created`` is set when the manifest is first written and never changed.

        A label the run already has raises a :class:`LabelWarning` (reruns included) and is
        left as is. Concurrent tasks resolving the same identity all reach here until one of
        them has written the hash; see :func:`update_run_manifest` for the retries and the
        remaining race.
        """
        path = Path(output_folder) / RUN_MANIFEST_FILENAME
        labels = validate_labels(labels)
        present: list[str] = []

        def mutate(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
            now = utcnow()
            manifest = manifest or {
                "folder_id": entry.folder_id,
                "namespace": entry.namespace,
                "config_hashes": [],
                "configs": {},
                "created": now,
            }
            hashes = list(manifest.get("config_hashes", []))
            current = list(manifest.get("labels", []))
            present[:] = [label for label in labels if label in current]
            new_labels = [label for label in labels if label not in current]
            if identity.hash in hashes and not new_labels:
                return None
            if identity.hash not in hashes:
                manifest["config_hashes"] = [*hashes, identity.hash]
                manifest["configs"] = {**manifest.get("configs", {}),
                                       identity.hash: {"config": identity.materialized,
                                                       "tree": identity.tree}}
                manifest["config"] = identity.materialized
                manifest["tree"] = identity.tree
            if new_labels or "labels" not in manifest:
                manifest["labels"] = sorted({*current, *new_labels})
            manifest["updated"] = now
            return manifest

        update_run_manifest(path, mutate)
        warn_labels(output_folder, present, present=True)
        return path

    # --- one-stop helper ------------------------------------------------------------

    def resolve_output_folder(self, namespace: str, parent_dir: str | os.PathLike[str],
                              config: Any, additional_run_labels: Iterable[str] = ()
                              ) -> tuple[Path, Entry]:
        """Check versions, hash, claim a folder id, record the reverse and version indexes.

        Raises :class:`~config_ledger.versions.StaleRunsError` before claiming anything if an
        old version of a class this config uses still has fresh runs (skipped inside
        :func:`~config_ledger.versions.skip_version_check`, i.e. in sweep tasks whose driver
        already checked). Returns ``(output_folder, entry)``; the folder is created.

        Labels in the config's top-level ``run_labels`` key, plus ``additional_run_labels``,
        are added to the run (never removed: dropping a label from the config leaves existing
        runs alone). One already on the run raises a :class:`LabelWarning`.
        """
        labels = validate_labels([*config_run_labels(config),
                                  *validate_labels(additional_run_labels)])
        identity = self.identity(config)
        index = self.versions(namespace)
        nodes = identity.version_nodes()
        if not version_check_skipped():
            index.check(nodes)
        entry = self.get_or_create(namespace, identity)
        output_folder = Path(parent_dir) / entry.folder_id
        output_folder.mkdir(parents=True, exist_ok=True)
        self.register_output_dir(namespace, parent_dir)
        self.write_run_manifest(output_folder, entry, identity, labels)
        index.record(nodes, entry.folder_id, output_folder)
        return output_folder, entry

    def lookup_output_folder(self, namespace: str, parent_dir: str | os.PathLike[str],
                             config: Any) -> Path | None:
        """Read-only counterpart of :meth:`resolve_output_folder`, for a downstream stage
        that needs an upstream stage's folder without claiming anything."""
        entry = self.find(namespace, self.identity(config))
        return None if entry is None else Path(parent_dir) / entry.folder_id
