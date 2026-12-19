"""The core library. The CLI is a thin layer on top, so training code can use it directly::

    from akte import Vault
    run = Vault.from_settings().push(models="out/", build="build.yaml", metrics_file="metrics.json")

Bucket layout (under s3://<bucket>/<prefix>/)::

    projects/<project>/project.json                   <- task, profile and akte.yaml, set by the first push
    projects/<project>/runs/<run_id>/manifest.json   <- written last: the commit marker
    projects/<project>/runs/<run_id>/{model,config,metrics,extra,env,git,project,build}/...
    projects/<project>/aliases/<name>.json            <- the only objects that ever change
    datasets/<fingerprint>.json                       <- file list of one exact dataset
    datasets/names/<name>/<version>.json              <- a name for a stored dataset, never changed
    blobs/sha256/<ab>/<sha256>                        <- data files, stored once by content
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Union

import yaml

from akte import datasets as dataset_catalog
from akte import profiles as profile_catalog
from akte import tasks as task_catalog
from akte import utils
from akte.datasets import Dataset, DatasetUse, DatasetVersion
from akte.errors import RunNotFound, VaultError
from akte.manifest import DataEntry, FileEntry, Manifest
from akte.settings import DEFINITION_FILE, Settings, cache_dir, load_settings, project_root
from akte.store import ProgressCallback, S3Store

PathLike = Union[str, "os.PathLike[str]"]
Paths = Union[PathLike, Iterable[PathLike], None]


def _load_build(build: dict[str, Any] | PathLike | None) -> tuple[dict[str, Any] | None, bytes | None]:
    """The build form as a dict, plus the bytes to store with the run."""
    if build is None:
        return None, None
    if isinstance(build, dict):
        form = profile_catalog.normalise(build)
        return form, yaml.safe_dump(form, sort_keys=False).encode()
    path = Path(build)
    form = utils.load_structured(path)
    if form is None:
        raise VaultError(f"can't read {path} (expected a YAML, JSON or TOML mapping)")
    return profile_catalog.normalise(form), path.read_bytes()


def load_definition() -> dict[str, Any]:
    """This project's akte.yaml (labels, input format, evaluation suite, ...)."""
    path = project_root() / DEFINITION_FILE
    if not path.is_file():
        raise VaultError(f"no {DEFINITION_FILE} in {path.parent}: run `akte init` to create it from the profile")
    try:
        form = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise VaultError(f"{path} isn't valid YAML: {exc}") from None
    return profile_catalog.normalise(form) if form is not None else {}


def read_metrics(metrics_file: PathLike | None, metrics: dict[str, float] | None) -> dict[str, float]:
    """Every number in the metrics file (flattened to dotted keys), then explicit values on top."""
    found: dict[str, float] = {}
    if metrics_file:
        path = Path(metrics_file).resolve()
        tree = utils.load_structured(path)
        if tree is None:
            raise VaultError(f"can't read metrics from {path} (expected a JSON, YAML or TOML object)")
        found.update({k: float(v) for k, v in utils.flatten(tree).items() if utils.is_number(v)})
    found.update({k: float(v) for k, v in (metrics or {}).items()})
    return found


def check_folder(
    settings: Settings,
    *,
    build: dict[str, Any] | PathLike | None = None,
    metrics: dict[str, float] | None = None,
    check_build: bool = False,
    check_metrics: bool = False,
) -> tuple[profile_catalog.Profile, list[str]]:
    """Check this folder's akte.yaml, and optionally a build form and metrics. Offline."""
    if not settings.task:
        raise VaultError("no task set for this project: run `akte init --task TASK` (list them with `akte tasks`)")
    task = task_catalog.describe(settings.task)
    profile = profile_catalog.resolve(settings.profile, task["id"])
    form = load_definition()
    problems = profile_catalog.check_project(profile, form, task["subtask"])
    if check_build:
        problems += profile_catalog.check_build(profile, _load_build(build)[0], form)
    if check_metrics:
        problems += profile_catalog.check_metrics(profile, form, metrics or {})
    return profile, problems


def _changed_fields(old: dict[str, Any], new: dict[str, Any]) -> str:
    keys = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    return ", ".join(keys) or "formatting only"


def _refuse_clashes(names: list[str]) -> None:
    clashes = sorted(name for name, n in Counter(names).items() if n > 1)
    if clashes:
        raise VaultError(f"two inputs would be stored at the same path: {', '.join(clashes)}")


def _cache_write(path: Path, raw: bytes) -> None:
    """Write a cache file so that a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def _as_paths(value: Paths) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [Path(value)]
    return [Path(v) for v in value]


@dataclass
class Upload:
    source: Path | bytes  # a local file, or small in-memory content (e.g. the git diff)
    key: str
    size: int


@dataclass
class PushPlan:
    """Everything a push will do, worked out before anything is uploaded."""

    manifest: Manifest
    uploads: list[Upload]
    new_blobs: int  # data files that aren't in the bucket yet
    warnings: list[str] = field(default_factory=list)
    registration: bytes | None = None  # set on the project's first push, or when akte.yaml's version goes up
    registration_mode: str = "create"  # "create" (conditional) or "update"

    @property
    def upload_bytes(self) -> int:
        return sum(u.size for u in self.uploads)


@dataclass
class DatasetPushPlan:
    """Everything `datasets push` will do, worked out before anything is uploaded."""

    version: DatasetVersion
    entries: list[DataEntry]
    uploads: list[Upload]
    new_blobs: int  # data files that aren't in the bucket yet
    unchanged: bool = False  # that version already has exactly these files: nothing to do

    @property
    def upload_bytes(self) -> int:
        return sum(u.size for u in self.uploads)


class Vault:
    def __init__(self, settings: Settings, store: S3Store | None = None):
        if not settings.bucket:
            raise VaultError(
                "no bucket configured: run `akte init --global --bucket NAME` or set AKTE_BUCKET"
            )
        self.settings = settings
        self.store = store or S3Store(
            settings.bucket,
            profile=settings.aws_profile,
            region=settings.region,
            endpoint_url=settings.endpoint_url,
        )
        prefix = (settings.prefix or "").strip("/")
        self.root = f"{prefix}/" if prefix else ""

    @classmethod
    def from_settings(cls, **overrides: str | None) -> Vault:
        """A Vault configured from .akte.toml / global config / AKTE_* env vars."""
        return cls(load_settings(**overrides))

    # -- bucket layout: the only place that knows where things live --------------

    def project_prefix(self, project: str) -> str:
        return f"{self.root}projects/{project}/"

    def run_prefix(self, project: str, run_id: str) -> str:
        return f"{self.project_prefix(project)}runs/{run_id}/"

    def manifest_key(self, project: str, run_id: str) -> str:
        return self.run_prefix(project, run_id) + "manifest.json"

    def alias_key(self, project: str, name: str) -> str:
        return f"{self.project_prefix(project)}aliases/{name}.json"

    def dataset_key(self, fingerprint: str) -> str:
        return f"{self.root}datasets/{fingerprint}.json"

    def dataset_version_key(self, name: str, version: str) -> str:
        return f"{self.root}datasets/names/{name}/{version}.json"

    def blob_key(self, sha256: str) -> str:
        return f"{self.root}blobs/sha256/{sha256[:2]}/{sha256}"

    def registration_key(self, project: str) -> str:
        return f"{self.project_prefix(project)}project.json"

    def project_name(self, project: str | None = None) -> str:
        name = project or self.settings.project
        if not name:
            raise VaultError("no project set: run `akte init` in your project folder, or pass --project")
        if not utils.PROJECT_NAME.match(name):
            raise VaultError(f"invalid project name {name!r}: use letters, digits, '.', '_' or '-'")
        return name

    # -- task ----------------------------------------------------------------------

    def task_ref(self) -> str:
        if not self.settings.task:
            raise VaultError(
                "no task set for this project: run `akte init --task TASK` (list them with `akte tasks`)"
            )
        return self.settings.task

    def registration(self, project: str | None = None) -> dict[str, Any] | None:
        """The project's registered task, written by its first push (None if it has none yet)."""
        raw = self.store.read(self.registration_key(self.project_name(project)))
        return json.loads(raw) if raw else None

    def check_registration(
        self,
        project: str,
        task: dict[str, Any],
        profile: str | None = None,
        definition: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """The project's registration, or None if it has none yet. Raises if this
        folder's task, profile or akte.yaml conflicts with it."""
        registered = self.registration(project)
        if registered is None:
            return None
        if task_catalog.ref(registered["task"]) != task_catalog.ref(task):
            raise VaultError(
                f"project {project!r} is registered as task {task_catalog.ref(registered['task'])!r}, "
                f"but this folder says {task_catalog.ref(task)!r}. A project's task can't change: "
                "use a new project name for a different task."
            )
        registered_profile = registered.get("profile")
        if profile and registered_profile and registered_profile.split("@")[0] != profile.split("@")[0]:
            raise VaultError(
                f"project {project!r} uses profile {registered_profile!r}, but this folder says {profile!r}. "
                "A project's profile can't change: use a new project name."
            )
        registered_definition = registered.get("definition")
        if definition and registered_definition and definition["sha256"] != registered_definition.get("sha256"):
            version = definition.get("version")
            registered_version = registered_definition.get("version") or 0
            if not isinstance(version, int) or version <= registered_version:
                changed = _changed_fields(registered_definition.get("form") or {}, definition.get("form") or {})
                raise VaultError(
                    f"akte.yaml differs from version {registered_version} registered for project {project!r} "
                    f"(changed: {changed}). All builds of a project share one definition: if the change is "
                    f"intended, set `version: {registered_version + 1}` in akte.yaml."
                )
        return registered

    def _register(self, project: str, record: bytes) -> None:
        if self.store.create(self.registration_key(project), record):
            return
        # Another push registered the project after this one was planned. Go on only if
        # it registered the same task, profile and akte.yaml that this push would have.
        mine = json.loads(record)
        registered = self.check_registration(project, mine["task"], mine["profile"], mine["definition"])
        if registered is None:
            raise VaultError(f"another push is registering project {project!r} right now; try again")
        theirs = (registered.get("profile"), (registered.get("definition") or {}).get("sha256"))
        if theirs != (mine["profile"], mine["definition"]["sha256"]):
            raise VaultError(
                f"another push registered project {project!r} while this one was being prepared; push again"
            )

    # -- profile ---------------------------------------------------------------------

    def profile(self) -> profile_catalog.Profile:
        """The profile this project's builds are checked against."""
        return profile_catalog.resolve(self.settings.profile, task_catalog.describe(self.task_ref())["id"])

    def definition_path(self) -> Path:
        return project_root() / DEFINITION_FILE

    def load_definition(self) -> dict[str, Any]:
        return load_definition()

    def check(self, **kwargs: Any) -> list[str]:
        """Everything wrong with akte.yaml, and optionally a build form and metrics. Offline."""
        return check_folder(self.settings, **kwargs)[1]

    def definition(self, project: str | None = None) -> dict[str, Any] | None:
        """The registered akte.yaml of a project (None if it has no builds yet)."""
        registered = self.registration(project) or {}
        return (registered.get("definition") or {}).get("form")

    # -- push --------------------------------------------------------------------

    def plan_push(
        self,
        *,
        project: str | None = None,
        models: Paths = None,
        configs: Paths = None,
        extras: Paths = None,
        data: Paths = None,
        metrics_file: PathLike | None = None,
        metrics: dict[str, float] | None = None,
        build: dict[str, Any] | PathLike | None = None,
        tags: dict[str, str] | None = None,
        message: str = "",
        capture_git: bool = True,
        capture_env: bool = True,
    ) -> PushPlan:
        """Hash everything, check it against the profile and work out what needs
        uploading. Reads from S3, writes nothing."""
        project = self.project_name(project)
        models, configs, extras, data = (_as_paths(x) for x in (models, configs, extras, data))
        if not (models or configs or extras or data or metrics_file or metrics):
            raise VaultError(
                "nothing to push: give at least one of --model, --config, --metrics/--metric, --data, --extra"
            )
        task = task_catalog.describe(self.task_ref())
        profile = profile_catalog.resolve(self.settings.profile, task["id"])
        form = self.load_definition()
        build_form, build_bytes = _load_build(build)
        definition = {"version": form.get("version"), "sha256": profile_catalog.definition_sha(form)}
        registered = self.check_registration(project, task, profile.key, {**definition, "form": form})
        run_id = utils.new_run_id()

        # 1. Files stored inside the run: runs/<id>/<kind>/<name>
        sources: list[tuple[Path | bytes, str, str]] = []  # (file or bytes, name in run, kind)
        for kind, paths in (("model", models), ("config", configs), ("extra", extras)):
            for path in paths:
                sources += [(file, f"{kind}/{name}", kind) for file, name in utils.iter_files(path)]

        # 2. Params, parsed from YAML/JSON/TOML configs (prefixed by file name if there are several).
        parsed = [(file, utils.load_structured(file)) for path in configs for file, _ in utils.iter_files(path)]
        parsed = [(file, tree) for file, tree in parsed if tree]
        params: dict[str, Any] = {}
        for file, tree in parsed:
            flat = utils.flatten(tree)
            params.update({f"{file.stem}.{k}": v for k, v in flat.items()} if len(parsed) > 1 else flat)

        # 3. Metrics: every number in the metrics file, then explicit values on top.
        all_metrics = read_metrics(metrics_file, metrics)
        if metrics_file:
            metrics_path = Path(metrics_file).resolve()
            sources.append((metrics_path, f"metrics/{metrics_path.name}", "metrics"))

        # 4. Reproducibility: git state + lockfiles in the current folder.
        git, diff = utils.git_snapshot() if capture_git else ({}, None)
        if diff:
            sources.append((diff, "git/diff.patch", "git"))
        if capture_env:
            for name in utils.LOCKFILES:
                if (Path.cwd() / name).is_file():
                    sources.append((Path.cwd() / name, f"env/{name}", "env"))

        # 5. The profile: akte.yaml, build.yaml and the metrics must all meet it.
        problems = profile_catalog.check_project(profile, form, task["subtask"])
        problems += profile_catalog.check_build(profile, build_form, form)
        problems += profile_catalog.check_metrics(profile, form, all_metrics)
        if profile.id == "quantization" and isinstance(build_form, dict):
            for source, _, kind in sources:
                if kind == "model" and isinstance(source, Path) and source.name == "quantize_config.json":
                    config = utils.load_structured(source)
                    problems += profile_catalog.check_quantize_config(build_form, config or {})
        if problems:
            listed = "\n".join(f"  - {p}" for p in problems[:30])
            more = f"\n  ... and {len(problems) - 30} more" if len(problems) > 30 else ""
            raise VaultError(f"this build doesn't meet profile {profile.key}:\n{listed}{more}")
        broken = self._dataset_ref_problems(("build.yaml", build_form), (DEFINITION_FILE, form))
        if broken:
            listed = "\n".join(f"  - {p}" for p in broken)
            raise VaultError(f"these {dataset_catalog.SCHEME} dataset references don't work:\n{listed}")
        sources.append((self.definition_path().read_bytes(), f"project/{DEFINITION_FILE}", "project"))
        if build_bytes is not None:
            sources.append((build_bytes, "build/build.yaml", "build"))

        files: list[FileEntry] = []
        uploads: list[Upload] = []
        for source, name, kind in sources:
            if isinstance(source, bytes):
                size, digest = len(source), utils.sha256_bytes(source)
            else:
                size, digest = source.stat().st_size, utils.sha256_file(source)
            files.append(FileEntry(path=name, size=size, sha256=digest, kind=kind))
            uploads.append(Upload(source, self.run_prefix(project, run_id) + name, size))

        # 6. Data: content-addressed blobs shared by every run and project, so a
        #    file that is already in the bucket is never uploaded again.
        data_entries, blob_files = dataset_catalog.hash_files(data)
        _refuse_clashes([f.path for f in files] + [d.path for d in data_entries] + ["manifest.json"])

        fingerprint = None
        new_blobs = 0
        if data_entries:
            fingerprint = dataset_catalog.fingerprint(data_entries)
            data_uploads, new_blobs = self._data_uploads(data_entries, blob_files, fingerprint)
            uploads = data_uploads + uploads

        manifest = Manifest(
            run_id=run_id,
            project=project,
            created_at=utils.utc_now().isoformat(timespec="milliseconds"),
            task=task,
            profile=profile.key,
            definition=definition,
            build=build_form or {},
            message=message,
            user=utils.whoami(),
            host=utils.hostname(),
            tags=dict(tags or {}),
            params=params,
            metrics=all_metrics,
            git=git,
            files=files,
            data=data_entries,
            data_fingerprint=fingerprint,
        )
        warnings = []
        if git.get("dirty"):
            warnings.append("uncommitted changes in git; the diff of tracked files is saved as git/diff.patch")
        risky = utils.secret_like(params)
        if risky:
            warnings.append(f"these config values look like secrets and will be uploaded: {', '.join(risky)}")
        registration, mode = None, "create"
        current = {**definition, "form": form}
        if registered is None:
            record = {
                "project": project,
                "task": task,
                "profile": profile.key,
                "definition": current,
                "history": [],
                "registered_at": manifest.created_at,
                "registered_by": manifest.user,
            }
            registration = json.dumps(record, indent=2).encode()
        elif (registered.get("definition") or {}).get("sha256") != definition["sha256"] or registered.get("profile") != profile.key:
            # akte.yaml's version went up (checked above), or the registration predates profiles.
            previous = registered.get("definition")
            record = {
                **registered,
                "profile": profile.key,
                "definition": current,
                "history": list(registered.get("history") or []) + ([previous] if previous else []),
                "updated_at": manifest.created_at,
                "updated_by": manifest.user,
            }
            registration, mode = json.dumps(record, indent=2).encode(), "update"
        return PushPlan(
            manifest, uploads, new_blobs=new_blobs, warnings=warnings, registration=registration, registration_mode=mode
        )

    def execute_push(
        self,
        plan: PushPlan,
        *,
        aliases: Iterable[str] = (),
        callback: ProgressCallback | None = None,
    ) -> Manifest:
        """Upload a plan. The manifest goes last because it is the commit marker:
        an interrupted push leaves nothing visible behind."""
        aliases = list(aliases)
        for name in aliases:
            self.check_alias_name(name)
        manifest = plan.manifest
        if plan.registration is not None and plan.registration_mode == "create":
            self._register(manifest.project, plan.registration)
        elif plan.registration is not None:
            self.store.write(self.registration_key(manifest.project), plan.registration, "application/json")
        self._upload(plan.uploads, callback)
        self.store.write(
            self.manifest_key(manifest.project, manifest.run_id),
            manifest.to_json().encode(),
            "application/json",
        )
        for name in aliases:
            self.set_alias(name, manifest.run_id, project=manifest.project)
        return manifest

    def push(
        self,
        *,
        aliases: Iterable[str] = (),
        callback: ProgressCallback | None = None,
        **kwargs: Any,
    ) -> Manifest:
        """plan_push + execute_push in one call. Takes the same arguments as plan_push."""
        return self.execute_push(self.plan_push(**kwargs), aliases=aliases, callback=callback)

    def _upload(self, uploads: list[Upload], callback: ProgressCallback | None) -> None:
        for upload in uploads:
            if isinstance(upload.source, bytes):
                self.store.write(upload.key, upload.source)
                if callback:
                    callback(upload.size)
            else:
                self.store.upload(upload.source, upload.key, callback)

    def _missing_blobs(self, digests: list[str]) -> list[str]:
        with ThreadPoolExecutor(max_workers=16) as pool:
            present = list(pool.map(lambda d: self.store.exists(self.blob_key(d)), digests))
        return [d for d, found in zip(digests, present) if not found]

    def _data_uploads(
        self, entries: list[DataEntry], blob_files: dict[str, Path], fingerprint: str
    ) -> tuple[list[Upload], int]:
        """What a dataset still needs in the bucket: its new blobs, then its file list."""
        # Seen this exact dataset before? Then all its blobs exist: skip per-file checks.
        if self.store.exists(self.dataset_key(fingerprint)):
            return [], 0
        missing = self._missing_blobs(list(blob_files))
        index = json.dumps([asdict(d) for d in entries], indent=1).encode()
        uploads = [Upload(blob_files[d], self.blob_key(d), blob_files[d].stat().st_size) for d in missing]
        return uploads + [Upload(index, self.dataset_key(fingerprint), len(index))], len(missing)

    def _dataset_ref_problems(self, *forms: tuple[str, Any]) -> list[str]:
        """akte:<name>@<version> references that lack a version, or name nothing in the bucket."""
        problems: list[str] = []
        found: dict[str, bool] = {}
        for where, form in forms:
            for ref in dataset_catalog.references(form):
                if not ref.source.startswith(dataset_catalog.SCHEME):
                    continue
                named = dataset_catalog.parse_named(ref.source)
                if named is None or named[1] is None:
                    problems.append(f"{where} {ref.role}: {ref.source!r} needs a version, e.g. akte:<name>@v1")
                    continue
                key = self.dataset_version_key(named[0], named[1])
                if key not in found:
                    found[key] = self.store.exists(key)
                if not found[key]:
                    problems.append(f"{where} {ref.role}: no dataset {named[0]}@{named[1]} in the bucket (see `akte datasets`)")
        return problems

    # -- read --------------------------------------------------------------------

    def projects(self) -> list[str]:
        return sorted(self.store.list_dirs(f"{self.root}projects/"))

    def run_ids(self, project: str | None = None) -> list[str]:
        """Every run folder, including uncommitted ones (no manifest yet)."""
        return self.store.list_dirs(self.project_prefix(self.project_name(project)) + "runs/")

    def manifest(self, run_id: str, project: str | None = None) -> Manifest | None:
        """A run's manifest, or None if the run isn't committed.

        Manifests never change, so they're cached locally forever and listing
        only downloads the ones you haven't seen yet."""
        project = self.project_name(project)
        cached = cache_dir() / self.store.bucket / self.root / project / f"{run_id}.json"
        if cached.is_file():
            try:
                return Manifest.from_json(cached.read_bytes())
            except (ValueError, TypeError):
                cached.unlink(missing_ok=True)
        raw = self.store.read(self.manifest_key(project, run_id))
        if raw is None:
            return None  # still uploading, or an interrupted push
        manifest = Manifest.from_json(raw)
        _cache_write(cached, raw)
        return manifest

    def runs(self, project: str | None = None) -> list[Manifest]:
        """Committed runs, newest first."""
        project = self.project_name(project)
        ids = self.run_ids(project)
        with ThreadPoolExecutor(max_workers=16) as pool:
            found = [m for m in pool.map(lambda rid: self.manifest(rid, project), ids) if m]
        return sorted(found, key=lambda m: (m.created_at, m.run_id), reverse=True)

    def resolve(self, ref: str, project: str | None = None) -> str:
        """Turn 'latest', an alias, a run id, or a unique start/end of one into a run id."""
        project = self.project_name(project)
        if ref == "latest":
            runs = self.runs(project)
            if not runs:
                raise RunNotFound(f"project {project!r} has no runs yet")
            return runs[0].run_id
        if utils.ALIAS_NAME.match(ref):
            target = self.alias(ref, project)
            if target:
                return target["run_id"]
        ids = self.run_ids(project)
        if ref in ids:
            return ref
        matches = sorted(i for i in ids if i.startswith(ref) or i.endswith(ref))
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise RunNotFound(f"no run or alias {ref!r} in project {project!r}")
        raise RunNotFound(f"{ref!r} matches {len(matches)} runs ({', '.join(matches[:3])}, ...); use more of the id")

    def get(self, ref: str = "latest", project: str | None = None) -> Manifest:
        project = self.project_name(project)
        run_id = self.resolve(ref, project)
        manifest = self.manifest(run_id, project)
        if manifest is None:
            raise RunNotFound(f"run {run_id} is incomplete (no manifest.json; the push was probably interrupted)")
        return manifest

    # -- aliases -----------------------------------------------------------------

    @staticmethod
    def check_alias_name(name: str) -> None:
        if name == "latest" or not utils.ALIAS_NAME.match(name):
            raise VaultError(
                f"invalid alias {name!r}: start with a letter, then letters, digits, '.', '_' or '-' "
                "('latest' is reserved)"
            )

    def set_alias(self, name: str, ref: str, project: str | None = None) -> str:
        """Point an alias at a run. With bucket versioning on, S3 keeps every previous target."""
        project = self.project_name(project)
        self.check_alias_name(name)
        run_id = self.get(ref, project).run_id
        record = {"run_id": run_id, "set_at": utils.utc_now().isoformat(timespec="seconds"), "set_by": utils.whoami()}
        self.store.write(self.alias_key(project, name), json.dumps(record).encode(), "application/json")
        return run_id

    def alias(self, name: str, project: str | None = None) -> dict[str, Any] | None:
        raw = self.store.read(self.alias_key(self.project_name(project), name))
        return json.loads(raw) if raw else None

    def aliases(self, project: str | None = None) -> dict[str, dict[str, Any]]:
        project = self.project_name(project)
        prefix = self.project_prefix(project) + "aliases/"
        found: dict[str, dict[str, Any]] = {}
        for key in self.store.list_keys(prefix):
            raw = self.store.read(key) if key.endswith(".json") else None
            if raw:
                found[key[len(prefix) : -len(".json")]] = json.loads(raw)
        return found

    def remove_alias(self, name: str, project: str | None = None) -> None:
        project = self.project_name(project)
        self.check_alias_name(name)
        if self.alias(name, project) is None:
            raise VaultError(f"no alias named {name!r}")
        self.store.delete(self.alias_key(project, name))

    # -- pull --------------------------------------------------------------------

    def pull(
        self,
        manifest: Manifest,
        dest: PathLike,
        *,
        kinds: Iterable[str] | None = None,
        with_data: bool = False,
        callback: ProgressCallback | None = None,
    ) -> Path:
        """Download a run into dest, verifying every checksum. Data files are restored
        at their original relative paths (e.g. dest/data/train.csv)."""
        dest = Path(dest).resolve()
        wanted = set(kinds or ())
        jobs = [
            (self.run_prefix(manifest.project, manifest.run_id) + f.path, f.path, f.sha256, f.size)
            for f in manifest.files
            if not wanted or f.kind in wanted
        ]
        if with_data:
            jobs += [(self.blob_key(d.sha256), d.path, d.sha256, d.size) for d in manifest.data]
        self._download(jobs, dest, callback)
        (dest / "manifest.json").write_text(manifest.to_json())
        return dest

    def _download(self, jobs: list[tuple[str, str, str, int]], dest: Path, callback: ProgressCallback | None) -> None:
        """Download (key, name, sha256, size) jobs into dest, verifying every checksum."""
        dest.mkdir(parents=True, exist_ok=True)
        for key, name, digest, size in jobs:
            target = (dest / name).resolve()
            if not target.is_relative_to(dest):
                raise VaultError(f"refusing to write outside {dest}: {name}")
            if target.is_file() and utils.sha256_file(target) == digest:
                if callback:
                    callback(size)
                continue  # already there, e.g. from an earlier pull
            self.store.download(key, target, callback)
            if utils.sha256_file(target) != digest:
                target.unlink()
                raise VaultError(f"checksum mismatch for {name}: the stored copy is corrupt or was modified")

    # -- datasets ------------------------------------------------------------------

    def plan_dataset_push(
        self, data: Paths, *, name: str, version: str | None = None, message: str = ""
    ) -> DatasetPushPlan:
        """Hash a dataset and work out what to upload for name@version. Reads from S3,
        writes nothing. Without a version, the dataset gets the next one (v1, v2, ...),
        unless the name's newest version already has exactly these files."""
        if not dataset_catalog.NAME.match(name):
            raise VaultError(f"invalid dataset name {name!r}: use letters, digits, '.', '_' or '-'")
        if version is not None and not dataset_catalog.VERSION.match(version):
            raise VaultError(f"invalid dataset version {version!r}: use letters, digits, '.', '_' or '-'")
        paths = _as_paths(data)
        if not paths:
            raise VaultError("nothing to push: give a dataset file or folder")
        entries, blob_files = dataset_catalog.hash_files(paths)
        _refuse_clashes([d.path for d in entries])
        fingerprint = dataset_catalog.fingerprint(entries)
        existing = self.dataset_versions(name)
        if version is None:
            same = existing[-1] if existing else None  # the newest version
        else:
            same = next((v for v in existing if v.version == version), None)
        if same is not None and same.fingerprint == fingerprint:
            return DatasetPushPlan(same, entries, [], 0, unchanged=True)
        if version is None:
            version = dataset_catalog.next_version([v.version for v in existing])
        elif same is not None:
            raise VaultError(f"{name}@{version} already exists with other files, and a version never changes: pick another --version")
        record = DatasetVersion(
            name=name,
            version=version,
            fingerprint=fingerprint,
            files=len(entries),
            size=sum(d.size for d in entries),
            created_at=utils.utc_now().isoformat(timespec="milliseconds"),
            created_by=utils.whoami(),
            message=message,
        )
        uploads, new_blobs = self._data_uploads(entries, blob_files, fingerprint)
        return DatasetPushPlan(record, entries, uploads, new_blobs)

    def execute_dataset_push(self, plan: DatasetPushPlan, *, callback: ProgressCallback | None = None) -> DatasetVersion:
        """Upload a plan. The name goes last, so an interrupted push names nothing."""
        if plan.unchanged:
            return plan.version
        self._upload(plan.uploads, callback)
        record = json.dumps(asdict(plan.version), indent=2).encode()
        if not self.store.create(self.dataset_version_key(plan.version.name, plan.version.version), record):
            raise VaultError(f"someone else pushed {plan.version.ref} while this push ran: push again")
        return plan.version

    def push_dataset(
        self,
        data: Paths,
        *,
        name: str,
        version: str | None = None,
        message: str = "",
        callback: ProgressCallback | None = None,
    ) -> DatasetVersion:
        """plan_dataset_push + execute_dataset_push in one call."""
        plan = self.plan_dataset_push(data, name=name, version=version, message=message)
        return self.execute_dataset_push(plan, callback=callback)

    def _dataset_cache(self, key: str) -> Path:
        # Objects under datasets/ never change once written, so a local copy stays valid.
        # Project names can't start with '.', so this folder never clashes with a project's.
        return cache_dir() / self.store.bucket / self.root / ".datasets" / key[len(f"{self.root}datasets/") :]

    def _read_fixed_json(self, key: str) -> Any:
        """A JSON object under datasets/ (None if it doesn't exist), through the local cache."""
        cached = self._dataset_cache(key)
        if cached.is_file():
            try:
                return json.loads(cached.read_bytes())
            except ValueError:
                cached.unlink(missing_ok=True)
        raw = self.store.read(key)
        if raw is None:
            return None
        value = json.loads(raw)
        _cache_write(cached, raw)
        return value

    def dataset_versions(self, name: str | None = None) -> list[DatasetVersion]:
        """Named versions of stored datasets (all, or one name's), by name, oldest first."""
        if name is not None and not dataset_catalog.NAME.match(name):
            return []
        prefix = f"{self.root}datasets/names/"
        keys = []
        for key in self.store.list_keys(prefix + (f"{name}/" if name else "")):
            parts = key[len(prefix) :].split("/")
            if (
                len(parts) == 2
                and parts[1].endswith(".json")
                and dataset_catalog.NAME.match(parts[0])
                and dataset_catalog.VERSION.match(parts[1][: -len(".json")])
            ):
                keys.append(key)
        with ThreadPoolExecutor(max_workers=16) as pool:
            records = list(pool.map(self._read_fixed_json, keys))
        known = {f.name for f in fields(DatasetVersion)}
        found = [DatasetVersion(**{k: v for k, v in r.items() if k in known}) for r in records if isinstance(r, dict)]
        return sorted(found, key=lambda v: (v.name, v.created_at, v.version))

    def stored_fingerprints(self) -> list[str]:
        """The fingerprint of every dataset stored in the bucket."""
        prefix = f"{self.root}datasets/"
        found = []
        for key in self.store.list_keys(prefix):
            stem = key[len(prefix) :].removesuffix(".json")
            if key.endswith(".json") and len(stem) == 64 and dataset_catalog.FINGERPRINT.match(stem):
                found.append(stem)
        return sorted(found)

    def dataset_files(self, fingerprint: str) -> list[DataEntry]:
        """The files of a stored dataset."""
        index = self._read_fixed_json(self.dataset_key(fingerprint))
        if not isinstance(index, list):
            raise VaultError(f"no stored dataset with fingerprint {fingerprint[:12]}")
        return [DataEntry(path=d["path"], size=d["size"], sha256=d["sha256"]) for d in index]

    def resolve_dataset(self, ref: str) -> str:
        """The fingerprint of a stored dataset, from name@version, a name (its newest version),
        or a fingerprint or a unique start of one. akte: in front is allowed."""
        body = ref[len(dataset_catalog.SCHEME) :] if ref.startswith(dataset_catalog.SCHEME) else ref
        if len(body) == 64 and dataset_catalog.FINGERPRINT.match(body) and self.store.exists(self.dataset_key(body)):
            return body  # a whole fingerprint: one request, no listing
        named = dataset_catalog.parse_named(ref)
        if named:
            name, version = named
            versions = self.dataset_versions(name)
            if versions and version is None:
                return versions[-1].fingerprint
            match = next((v for v in versions if v.version == version), None)
            if match:
                return match.fingerprint
            if versions:
                raise VaultError(f"dataset {name} has no version {version!r} (it has {', '.join(v.version for v in versions)})")
        if dataset_catalog.FINGERPRINT.match(body):
            matches = [fp for fp in self.stored_fingerprints() if fp.startswith(body)]
            if len(matches) == 1:
                return matches[0]
            if matches:
                raise VaultError(f"{body!r} matches {len(matches)} datasets; use more of the fingerprint")
        raise VaultError(f"no stored dataset {ref!r} (list them with `akte datasets`)")

    def _definition_forms(self, project: str) -> dict[str, Any]:
        """Every akte.yaml a project has registered (the current one and earlier ones), by sha256."""
        registered = self.registration(project) or {}
        entries = [registered.get("definition"), *(registered.get("history") or [])]
        return {e["sha256"]: e.get("form") for e in entries if isinstance(e, dict) and e.get("sha256")}

    def datasets(self, project: str | None = None) -> list[Dataset]:
        """Every dataset stored in the bucket and every dataset that runs name by source,
        with the runs that used each one, most recently used first. With a project, only
        the datasets that its runs used."""
        stored = {fp: Dataset("stored", fingerprint=fp) for fp in self.stored_fingerprints()}
        named: dict[str, DatasetVersion] = {}
        for version in self.dataset_versions():
            entry = stored.setdefault(version.fingerprint, Dataset("stored", fingerprint=version.fingerprint))
            entry.versions.append(version)
            entry.files, entry.size = version.files, version.size
            named[version.ref] = version
        referenced: dict[tuple[str, str | None], Dataset] = {}
        for name in [self.project_name(project)] if project else self.projects():
            forms = self._definition_forms(name)
            for run in self.runs(name):
                if run.data_fingerprint:
                    entry = stored.setdefault(run.data_fingerprint, Dataset("stored", fingerprint=run.data_fingerprint))
                    entry.files, entry.size = len(run.data), run.data_size
                    entry.uses.append(DatasetUse(name, run.run_id, run.created_at, "data"))
                form = forms.get((run.definition or {}).get("sha256"))
                for ref in dataset_catalog.references(run.build) + dataset_catalog.references(form):
                    use = DatasetUse(name, run.run_id, run.created_at, ref.role, ref.split)
                    scheme = dataset_catalog.SCHEME
                    version = named.get(ref.source[len(scheme) :]) if ref.source.startswith(scheme) else None
                    if version:
                        stored[version.fingerprint].uses.append(use)
                    else:
                        key = (ref.source, ref.revision)
                        referenced.setdefault(key, Dataset("reference", source=ref.source, revision=ref.revision))
                        referenced[key].uses.append(use)
        found = list(stored.values()) + list(referenced.values())
        if project:
            found = [d for d in found if d.uses]
        for entry in found:
            if entry.kind == "stored" and entry.files is None:  # e.g. left by an interrupted push
                files = self.dataset_files(str(entry.fingerprint))
                entry.files, entry.size = len(files), sum(f.size for f in files)
            entry.uses.sort(key=lambda u: (u.created_at, u.run_id), reverse=True)
        return sorted(found, key=lambda d: d.last_activity, reverse=True)

    def find_datasets(self, ref: str) -> list[Dataset]:
        """What a reference means: a source as build.yaml names it (one dataset per revision),
        or one stored dataset (see resolve_dataset)."""
        catalog = self.datasets()
        by_source = [d for d in catalog if d.kind == "reference" and d.source == ref]
        if by_source:
            return by_source
        fingerprint = self.resolve_dataset(ref)
        return [d for d in catalog if d.fingerprint == fingerprint] or [Dataset("stored", fingerprint=fingerprint)]

    def pull_dataset(self, ref: str, dest: PathLike, *, callback: ProgressCallback | None = None) -> Path:
        """Download a stored dataset into dest, verifying every checksum. Files keep their
        stored paths (e.g. dest/data/train.csv)."""
        entries = self.dataset_files(self.resolve_dataset(ref))
        dest = Path(dest).resolve()
        self._download([(self.blob_key(d.sha256), d.path, d.sha256, d.size) for d in entries], dest, callback)
        return dest
