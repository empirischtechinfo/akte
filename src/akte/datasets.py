"""Datasets: the ones stored in the bucket, and the ones runs name by source.

Stored datasets are content-addressed. datasets/<fingerprint>.json lists their
files (path, size, sha256), and every file is a blob under blobs/sha256/. A run
stores one with `push --data`. `akte datasets push` stores one on its own and
gives it a name and a version (datasets/names/<name>/<version>.json), which
never changes after it is written.

Referenced datasets aren't uploaded: build.yaml and the eval sets in akte.yaml
name them by source and revision (hf:org/name, s3://..., a path). Large datasets
belong here. A build names a stored dataset as akte:<name>@<version>.

This module holds the records and the rules. Vault does the reading and writing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from akte import utils
from akte.manifest import DataEntry

SCHEME = "akte:"  # how build.yaml and akte.yaml name a stored dataset: akte:<name>@<version>
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{6,64}$")  # a fingerprint, or a start of one
_NUMBERED = re.compile(r"^v(\d+)$")


@dataclass
class DatasetVersion:
    """A named version of a stored dataset. Written once and never changed."""

    name: str
    version: str
    fingerprint: str
    files: int
    size: int
    created_at: str  # ISO 8601, UTC
    created_by: str = ""
    message: str = ""

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"


@dataclass
class DatasetUse:
    """One run that trained on a dataset, or was scored on it."""

    project: str
    run_id: str
    created_at: str
    role: str  # "data" (push --data), or where the run names it: "data.train", "eval_sets.test", ...
    split: str | None = None


@dataclass
class Dataset:
    kind: str  # "stored" (in the bucket) or "reference" (named by source, not uploaded)
    fingerprint: str | None = None  # stored only
    versions: list[DatasetVersion] = field(default_factory=list)  # stored only: its names, oldest first
    source: str | None = None  # reference only
    revision: str | None = None  # reference only
    files: int | None = None
    size: int | None = None
    uses: list[DatasetUse] = field(default_factory=list)  # newest first

    @property
    def label(self) -> str:
        if self.kind == "stored":
            return ", ".join(v.ref for v in self.versions) or str(self.fingerprint)[:12]
        return str(self.source)

    @property
    def runs(self) -> int:
        return len({(u.project, u.run_id) for u in self.uses})

    @property
    def last_activity(self) -> str:
        times = [u.created_at for u in self.uses] + [v.created_at for v in self.versions]
        return max(times, default="")


@dataclass(frozen=True)
class Reference:
    """A dataset that a build form or a project definition names by source."""

    role: str  # where it is named, e.g. data.train or eval_sets.test
    source: str
    revision: str | None
    split: str | None


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def references(form: Any, role: str = "") -> list[Reference]:
    """Every dataset a form names: each mapping below the top level that has a string `source`."""
    found: list[Reference] = []
    if isinstance(form, dict):
        if role and isinstance(form.get("source"), str):
            found.append(Reference(role, form["source"], _text(form.get("revision")), _text(form.get("split"))))
        for key, value in form.items():
            found += references(value, f"{role}.{key}" if role else str(key))
    elif isinstance(form, list):
        for item in form:
            found += references(item, role)
    return found


def parse_named(ref: str) -> tuple[str, str | None] | None:
    """'name@version' or 'name', with or without akte: in front, as (name, version or None)."""
    body = ref[len(SCHEME) :] if ref.startswith(SCHEME) else ref
    name, at, version = body.partition("@")
    if not NAME.match(name) or (at and not VERSION.match(version)):
        return None
    return name, version or None


def next_version(existing: list[str]) -> str:
    """v1, v2, ...: one more than the highest numbered version so far."""
    numbers = [int(match.group(1)) for v in existing if (match := _NUMBERED.match(v))]
    return f"v{max(numbers, default=0) + 1}"


def hash_files(paths: list[Path]) -> tuple[list[DataEntry], dict[str, Path]]:
    """The entries of a dataset, and one local file for each distinct content hash."""
    entries: list[DataEntry] = []
    blobs: dict[str, Path] = {}
    for path in paths:
        for file, name in utils.iter_files(path):
            digest = utils.sha256_file(file)
            entries.append(DataEntry(path=name, size=file.stat().st_size, sha256=digest))
            blobs.setdefault(digest, file)
    return entries, blobs


def fingerprint(entries: list[DataEntry]) -> str:
    """One hash for a whole dataset: its files' paths and contents, in any order."""
    listing = "\n".join(sorted(f"{d.sha256}  {d.path}" for d in entries))
    return utils.sha256_bytes(listing.encode())
