"""The run manifest: the one record of everything a run contains.

A run is *committed* once its manifest.json exists, and a manifest is never
changed after it is written. That is what makes it safe to cache forever.
Bump SCHEMA_VERSION when you change the format, and keep reading old versions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

SCHEMA_VERSION = 3  # 2: added task. 3: added profile, definition, build. Older manifests still load.


def _from_dict(cls, payload: dict[str, Any]):
    """Build a dataclass, ignoring keys that a newer version of the tool may have added."""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in payload.items() if k in names})


@dataclass
class FileEntry:
    path: str  # relative to the run folder, e.g. "model/out/model.safetensors"
    size: int
    sha256: str
    kind: str  # model | config | metrics | extra | env | git


@dataclass
class DataEntry:
    path: str  # where the file is restored to, e.g. "data/train.csv"
    size: int
    sha256: str  # also the file's address in the blob store


@dataclass
class Manifest:
    run_id: str
    project: str
    created_at: str  # ISO 8601, UTC
    task: dict[str, Any] = field(default_factory=dict)  # {"id", "subtask", "catalog"}
    profile: str = ""  # e.g. "object-detection@1"
    definition: dict[str, Any] = field(default_factory=dict)  # akte.yaml used: {"version", "sha256"}
    build: dict[str, Any] = field(default_factory=dict)  # build.yaml, as checked against the profile
    message: str = ""
    user: str = ""
    host: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    git: dict[str, Any] = field(default_factory=dict)
    files: list[FileEntry] = field(default_factory=list)
    data: list[DataEntry] = field(default_factory=list)
    data_fingerprint: str | None = None  # one hash for the whole dataset
    schema_version: int = SCHEMA_VERSION

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def data_size(self) -> int:
        return sum(d.size for d in self.data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, raw: str | bytes) -> Manifest:
        payload = json.loads(raw)
        payload["files"] = [_from_dict(FileEntry, f) for f in payload.get("files", [])]
        payload["data"] = [_from_dict(DataEntry, d) for d in payload.get("data", [])]
        return _from_dict(cls, payload)
