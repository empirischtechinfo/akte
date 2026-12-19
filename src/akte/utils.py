"""Small helpers: ids, hashing, walking folders, parsing, git capture."""

from __future__ import annotations

import getpass
import hashlib
import json
import re
import secrets
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from akte.errors import VaultError

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

PROJECT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
# Aliases start with a letter, so they can never be confused with a run id.
ALIAS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{0,63}$")
KINDS = ("model", "config", "metrics", "extra", "env", "git", "project", "build")
LOCKFILES = ("uv.lock", "poetry.lock", "requirements.txt", "requirements.lock", "environment.yml", "pyproject.toml")
IGNORED = {".DS_Store", "__pycache__", ".git", ".ipynb_checkpoints"}
_SECRET_KEY = re.compile(
    r"(?:^|[_-])(?:secret|password|passwd|token|api[_-]?key|access[_-]?key|private[_-]?key)(?:$|[_-])",
    re.IGNORECASE,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_run_id() -> str:
    """Sortable and collision-resistant, e.g. 20261218-091503-3fa9c1."""
    return f"{utc_now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def whoami() -> str:
    try:
        return getpass.getuser()
    except Exception:  # some containers have no login name
        return "unknown"


def hostname() -> str:
    return socket.gethostname()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def iter_files(path: Path) -> list[tuple[Path, str]]:
    """Expand a file or folder into (file, stored name) pairs.

    A file is stored under its own name; a folder keeps its name as a prefix
    (``out/`` becomes ``out/model.bin``, ...), like ``cp -r`` would.
    """
    path = Path(path).resolve()
    if path.is_file():
        return [(path, path.name)]
    if not path.is_dir():
        raise VaultError(f"not found: {path}")
    found = []
    for item in sorted(path.rglob("*")):
        rel = item.relative_to(path)
        if item.is_file() and not IGNORED.intersection(rel.parts):
            found.append((item, f"{path.name}/{rel.as_posix()}"))
    if not found:
        raise VaultError(f"folder is empty: {path}")
    return found


def parse_pairs(items: list[str] | None, *, what: str, numeric: bool = False) -> dict[str, Any]:
    """Parse repeated KEY=VALUE options."""
    parsed: dict[str, Any] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise VaultError(f"{what} must look like KEY=VALUE, got {item!r}")
        if numeric:
            try:
                parsed[key] = float(value)
            except ValueError:
                raise VaultError(f"{what} {key!r} must be a number, got {value!r}") from None
        else:
            parsed[key] = value
    return parsed


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    return str(value)  # e.g. dates parsed from YAML


def flatten(tree: dict[str, Any], parent: str = "") -> dict[str, Any]:
    """{"optim": {"lr": 0.1}} -> {"optim.lr": 0.1}"""
    flat: dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{parent}.{key}" if parent else str(key)
        if isinstance(value, dict) and value:
            flat.update(flatten(value, name))
        else:
            flat[name] = jsonable(value)
    return flat


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_structured(path: Path) -> dict[str, Any] | None:
    """Parse a YAML, JSON or TOML file into a dict; None if it isn't one."""
    suffix = path.suffix.lower()
    try:
        text = path.read_text()
        if suffix in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        elif suffix == ".json":
            data = json.loads(text)
        elif suffix == ".toml":
            data = tomllib.loads(text)
        else:
            return None
    except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


def secret_like(params: dict[str, Any]) -> list[str]:
    """Params that look like credentials: a long value under a key like api_key or hf_token."""
    return sorted(
        key
        for key, value in params.items()
        if isinstance(value, str)
        and len(value) >= 16
        and " " not in value
        and _SECRET_KEY.search(key.rsplit(".", 1)[-1])
    )


def _git(*args: str, strip: bool = True) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, errors="replace", timeout=30, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if strip else result.stdout


def git_snapshot() -> tuple[dict[str, Any], bytes | None]:
    """Commit, branch, remote and dirty flag of the current repo, plus the
    uncommitted diff of tracked files (untracked files are not included)."""
    commit = _git("rev-parse", "HEAD")
    if not commit:
        return {}, None
    dirty = bool(_git("status", "--porcelain"))
    remote = _git("config", "--get", "remote.origin.url")
    info = {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "remote": re.sub(r"//[^/@]+@", "//", remote) if remote else None,  # drop embedded credentials
        "dirty": dirty,
    }
    diff = _git("diff", "HEAD", strip=False) if dirty else None
    return info, diff.encode() if diff else None
