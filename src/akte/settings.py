"""Where settings come from, lowest to highest priority:

1. global file   ~/.config/akte/config.toml  (bucket defaults for this machine)
2. project file  .akte.toml, found by walking up from the current folder
3. environment   AKTE_BUCKET, AKTE_PREFIX, AKTE_PROJECT, AKTE_PROFILE, ...
4. explicit overrides (CLI flags / keyword arguments)

Credentials never go in these files. `akte init --global` saves the keys that it asks for
in another file (see akte.credentials).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

PROJECT_FILE = ".akte.toml"
DEFINITION_FILE = "akte.yaml"  # the project definition, next to PROJECT_FILE
OLD_NAME = "mlvault"  # akte's name before 0.3.0: its files and variables are no longer read


STORAGES = ("s3", "azure")


@dataclass
class Settings:
    bucket: str | None = None  # the S3 bucket, or the Azure container
    prefix: str = "akte"  # everything lives under <bucket>/<prefix>/
    project: str | None = None
    task: str | None = None  # picked from the task catalog, e.g. "image-segmentation/semantic-segmentation"
    profile: str | None = None  # picked from `akte profiles`; default: the task's own profile
    storage: str = "s3"  # s3 (AWS or S3-compatible) or azure (Azure Blob Storage)
    aws_profile: str | None = None  # AWS profile name; None = default credential chain
    region: str | None = None
    endpoint_url: str | None = None  # S3-compatible stores (MinIO, R2, Ceph...), or an Azure blob endpoint
    azure_account: str | None = None  # Azure storage account name


def global_config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "akte" / "config.toml"


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "akte"


def project_root() -> Path:
    """The folder holding .akte.toml (and akte.yaml), or the current folder."""
    found = find_project_file()
    return found.parent if found else Path.cwd()


def find_project_file(start: Path | None = None) -> Path | None:
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        candidate = folder / PROJECT_FILE
        if candidate.is_file():
            return candidate
    return None


def load_settings(**overrides: str | None) -> Settings:
    known = {f.name for f in fields(Settings)}
    values: dict[str, object] = {}
    for path in (global_config_path(), find_project_file()):
        if path is not None and path.is_file():
            with path.open("rb") as fh:
                values.update(tomllib.load(fh))
    for name in known:
        from_env = os.environ.get(f"AKTE_{name.upper()}")
        if from_env:
            values[name] = from_env
    values.update({k: v for k, v in overrides.items() if v is not None})
    return Settings(**{k: v for k, v in values.items() if k in known})


def legacy_hints() -> list[str]:
    """Files and variables left from mlvault, akte's old name, that akte doesn't read."""
    hints = []
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / PROJECT_FILE).is_file():
            break
        if (folder / f".{OLD_NAME}.toml").is_file():
            hints.append(f"rename {folder / f'.{OLD_NAME}.toml'} to {PROJECT_FILE} ({OLD_NAME} is akte's old name)")
            break
    root = project_root()
    if (root / f"{OLD_NAME}.yaml").is_file() and not (root / DEFINITION_FILE).is_file():
        hints.append(f"rename {root / f'{OLD_NAME}.yaml'} to {DEFINITION_FILE}")
    old_config = global_config_path().parent.parent / OLD_NAME / "config.toml"
    if old_config.is_file() and not global_config_path().is_file():
        hints.append(f"move {old_config} to {global_config_path()}")
    old_variables = sorted(name for name in os.environ if name.startswith(f"{OLD_NAME.upper()}_"))
    if old_variables:
        hints.append(f"rename these variables to AKTE_*: {', '.join(old_variables)}")
    return hints


def read_settings_file(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh)


def write_settings(path: Path, values: dict[str, object], remove: tuple[str, ...] = ()) -> Path:
    """Merge values into a flat TOML file (keeps keys that are already there, except those in remove)."""
    current = {k: v for k, v in read_settings_file(path).items() if k not in remove}
    current.update({k: v for k, v in values.items() if v is not None})
    path.parent.mkdir(parents=True, exist_ok=True)
    # JSON string escaping is valid TOML basic-string escaping.
    path.write_text("".join(f"{k} = {json.dumps(str(v))}\n" for k, v in current.items()))
    return path
