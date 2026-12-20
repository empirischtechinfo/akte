"""Command-line interface: a thin layer over akte.vault.Vault."""

import enum
import functools
import json
import os
import re
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Optional

import typer
import yaml
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table
from rich.text import Text

from akte import __version__, credentials, utils
from akte import profiles as profile_catalog
from akte import tasks as task_catalog
from akte.datasets import Dataset
from akte.errors import VaultError
from akte.manifest import Manifest
from akte.settings import (
    PROJECT_FILE,
    STORAGES,
    Settings,
    global_config_path,
    legacy_hints,
    load_settings,
    read_settings_file,
    write_settings,
)
from akte.store import S3Store, azure_store
from akte.vault import DEFINITION_FILE, Vault, check_folder, read_metrics

# Locals are hidden in tracebacks so credentials never end up in a pasted error.
app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
alias_app = typer.Typer(help="Name runs (production, best, ...) so you can refer to them later.", no_args_is_help=True)
app.add_typer(alias_app, name="alias")
tasks_app = typer.Typer(help="Browse the task catalog (Hugging Face's task list). Each project picks one task.")
app.add_typer(tasks_app, name="tasks")
profiles_app = typer.Typer(help="Browse the task profiles: what every build of a task must record.")
app.add_typer(profiles_app, name="profiles")
datasets_app = typer.Typer(help="Datasets: stored in the bucket, or named by source in build.yaml and akte.yaml.")
app.add_typer(datasets_app, name="datasets")

out = Console()
err = Console(stderr=True)
MAX_ROWS = 40

Project = Annotated[Optional[str], typer.Option("--project", "-p", help="Project to use (default: the one in .akte.toml).")]
Ref = Annotated[str, typer.Argument(help="Run id (or a unique start/end of it), an alias, or 'latest'.")]


class Storage(str, enum.Enum):
    s3 = "s3"
    azure = "azure"


# -- helpers ---------------------------------------------------------------------


def friendly_errors(fn):
    """Print expected errors as one red line instead of a traceback."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except VaultError as exc:
            err.print(f"[red]error:[/] {escape(str(exc))}")
            for hint in legacy_hints():
                err.print(f"[yellow]hint:[/] {escape(hint)}")
        except NoCredentialsError:
            also = " (`aws configure` works too)" if credentials.aws_cli_installed() else ""
            err.print(
                "[red]error:[/] no AWS key found. Run `akte init --global` to enter an access key, "
                f"or set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY{also}."
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "?")
            err.print(f"[red]S3 error ({escape(str(code))}):[/] {escape(str(exc))}")
            if code in ("403", "AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken"):
                err.print("[yellow]hint:[/] run `akte init --global` to enter another access key")
        except BotoCoreError as exc:
            err.print(f"[red]AWS error:[/] {escape(str(exc))}")
        raise typer.Exit(1)

    return wrapper


def _vault() -> Vault:
    settings = load_settings()
    if _interactive():
        settings = _ask_what_is_missing(settings)
    return Vault(settings)


@contextmanager
def _progress(label: str, total: int, disable: bool = False):
    """A byte-based progress bar on stderr; yields the callback to advance it."""
    columns = (TextColumn("{task.description}"), BarColumn(), DownloadColumn(), TransferSpeedColumn(), TimeRemainingColumn())
    with Progress(*columns, console=err, transient=True, disable=disable or not err.is_terminal) as progress:
        task = progress.add_task(label, total=total)
        yield lambda n: progress.advance(task, n)


def _table(*headers: str) -> Table:
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")
    for header in headers:
        table.add_column(header)
    return table


def _count(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _local(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(iso)


def _fmt(value: Any, *, metric: bool = False) -> str:
    if value is None:
        return "-"
    if metric and isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return str(value)


def _aliases_by_run(vault: Vault, project: Optional[str]) -> dict[str, list[str]]:
    by_run: dict[str, list[str]] = {}
    for name, record in sorted(vault.aliases(project).items()):
        by_run.setdefault(record.get("run_id", ""), []).append(name)
    return by_run


def _pick_metrics(runs: list[Manifest], first: Optional[str], limit: int = 4) -> list[str]:
    """The sort metric first, then the metrics most runs have."""
    counts = Counter(key for run in runs for key in run.metrics)
    ordered = sorted(counts, key=lambda k: (-counts[k], k))
    return (([first] if first else []) + [k for k in ordered if k != first])[:limit]


def _print_pairs(title: str, values: dict[str, Any], *, metric: bool = False) -> None:
    if not values:
        return
    table = _table(title, "value")
    items = list(values.items())
    for key, value in items[:MAX_ROWS]:
        table.add_row(Text(key), Text(_fmt(value, metric=metric)))
    out.print(table)
    if len(items) > MAX_ROWS:
        out.print(f"[dim]... and {len(items) - MAX_ROWS} more {title} (see --json)[/]")


def _where(settings: Settings) -> str:
    """The bucket or container that the settings name, for messages."""
    if _is_azure(settings):
        account = f" in account {escape(settings.azure_account)}" if settings.azure_account else ""
        return f"Azure container {escape(str(settings.bucket))}{account}"
    return f"bucket {escape(str(settings.bucket))}"


# -- questions: what a push needs, and nothing more --------------------------------------

S3_BUCKET = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
AZURE_ACCOUNT = re.compile(r"[a-z0-9]{3,24}")
AZURE_CONTAINER = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _interactive() -> bool:
    """akte asks questions only when someone can answer them, and see them: not into a pipe."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def _is_azure(settings: Settings) -> bool:
    return (settings.storage or "s3").lower() == "azure"


def _ask(text: str, default: str | None = None, *, problem: Any = None, secret: bool = False) -> str:
    """Ask until the answer is not empty and problem(answer) finds nothing wrong with it."""
    while True:
        answer = typer.prompt(text, default=default, hide_input=secret).strip()
        found = "an answer is needed" if not answer else problem(answer) if problem else None
        if not found:
            return answer
        err.print(f"[red]error:[/] {found}")


def _s3_bucket(answer: str) -> str:
    return answer.removeprefix("s3://").strip("/")


def _ask_storage(settings: Settings) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Ask where the runs go. Returns the values for config.toml, and the old ones to drop."""
    current = (settings.storage or "s3").lower()
    storage = _ask(
        "Keep the runs in s3 or azure", current, problem=lambda a: None if a.lower() in STORAGES else "answer s3 or azure"
    ).lower()
    same = storage == current
    drop = () if same else ("endpoint_url", "region")  # they belonged to the other kind of storage
    if storage == "s3":
        bucket = _ask(
            "S3 bucket",
            settings.bucket if same else None,
            problem=lambda a: None
            if S3_BUCKET.fullmatch(_s3_bucket(a))
            else "an S3 bucket name has 3 to 63 lowercase letters, digits, '.' and '-'",
        )
        if _s3_bucket(bucket) != settings.bucket and "region" not in drop:
            drop += ("region",)  # a new bucket: akte finds its region again
        return {"storage": "s3", "bucket": _s3_bucket(bucket)}, drop
    account = _ask(
        "Azure storage account",
        settings.azure_account if same else None,
        problem=lambda a: None if AZURE_ACCOUNT.fullmatch(a) else "a storage account name has 3 to 24 lowercase letters and digits",
    )
    container = _ask(
        "Container",
        settings.bucket if same else None,
        problem=lambda a: None
        if 3 <= len(a) <= 63 and AZURE_CONTAINER.fullmatch(a)
        else "a container name has 3 to 63 lowercase letters, digits and single '-'",
    )
    return {"storage": "azure", "azure_account": account, "bucket": container}, drop


def _key_in_use(settings: Settings) -> tuple[str | None, bool]:
    """Where akte finds the key now, in words (None: nowhere), and whether it comes from the
    environment or the aws_profile setting, which win over a key that akte saves."""
    if _is_azure(settings):
        found = credentials.azure_secret(settings)
        return (found.source, found.source != credentials.SAVED_KEY) if found else (None, False)
    fixed = bool(settings.aws_profile) or any(os.environ.get(v) for v in credentials.AWS_VARIABLES)
    return credentials.aws_source(settings), fixed


def _ask_key(settings: Settings, in_use: str | None) -> Any:
    """Ask for an access key (S3), or an account key or SAS token (Azure). None: keep the one in use."""
    azure = _is_azure(settings)
    text = "Azure account key or SAS token" if azure else "AWS access key ID"
    if in_use:
        text += f" (press Enter to use {in_use})"
    while True:
        answer = typer.prompt(text, default="" if in_use else None, show_default=False, hide_input=azure).strip()
        if answer or in_use:
            break
        err.print("[red]error:[/] an answer is needed")
    if not answer:
        return None
    if not azure:
        return {"access_key_id": answer, "secret_access_key": _ask("AWS secret access key", secret=True)}
    kind = credentials.azure_kind(answer)
    account = settings.azure_account
    if kind == "connection_string":
        named = credentials.connection_string_account(answer)
        if named and account and named != account:
            raise VaultError(f"this connection string is for storage account {named!r}, not {account!r}")
        account = named or account
    return credentials.AzureSecret(kind, answer, account, "the key you entered")


def _test(settings: Settings, key: Any = None) -> str | None:
    """Reach the bucket with this key (None: the one akte finds). Returns an S3 bucket's region."""
    region = None
    if _is_azure(settings):
        azure_store(settings, key).check()
    else:
        region = S3Store(
            str(settings.bucket),
            profile=None if key else settings.aws_profile,
            region=settings.region,
            endpoint_url=settings.endpoint_url,
            keys=key or credentials.aws_keys(settings),
        ).region()
    shown = f" (region {region})" if region and not settings.endpoint_url else ""
    out.print(f"[green]ok:[/] {_where(settings)} is reachable{shown}")
    return region


def _setup_key(settings: Settings, *, ask: bool, replace: bool, check: bool = True, save_region: bool = False) -> None:
    """Ask for the key when akte has none (with replace: also when it has one). Then test the
    bucket (check), and save the new key. Nothing is saved when the test fails."""
    in_use, fixed = _key_in_use(settings)
    key = None
    if ask and not fixed and (replace or not in_use):
        key = _ask_key(settings, in_use)
    elif fixed and replace:
        out.print(f"using {in_use}")
    if check:
        region = _test(settings, key)
        machine = read_settings_file(global_config_path())
        if save_region and region and not (settings.region or settings.endpoint_url) and machine.get("bucket") == settings.bucket:
            write_settings(global_config_path(), {"region": region})
    if key is not None:
        if isinstance(key, credentials.AzureSecret):
            saved = credentials.save("azure", {"account": key.account or settings.azure_account, key.kind: key.value})
        else:
            saved = credentials.save("aws", key)
        out.print(f"saved the key in {escape(str(saved))}, which only you can read")


def _ask_what_is_missing(settings: Settings) -> Settings:
    """In a terminal, a command asks for the bucket and the key that akte doesn't have."""
    if not settings.bucket:
        out.print("akte needs to know where to keep the runs. The answers are saved for this machine.")
        values, drop = _ask_storage(settings)
        out.print(f"wrote {escape(str(write_settings(global_config_path(), values, remove=drop)))}")
        _setup_key(load_settings(), ask=True, replace=True, save_region=True)
    elif not _key_in_use(settings)[0]:
        _setup_key(settings, ask=True, replace=False)
    return load_settings()


def _version(value: bool) -> None:
    if value:
        out.print(f"akte {__version__}")
        raise typer.Exit()


# -- commands --------------------------------------------------------------------


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version and exit.")
    ] = False,
) -> None:
    """Keep ML training runs (models, configs, metrics, data) versioned in S3 or Azure Blob Storage."""


@app.command()
@friendly_errors
def init(
    bucket: Annotated[Optional[str], typer.Option(help="S3 bucket (or Azure container) to keep runs in.")] = None,
    project: Annotated[
        Optional[str], typer.Option("--project", "-p", help="Project name for this folder (default: the folder name).")
    ] = None,
    task: Annotated[
        Optional[str],
        typer.Option(help="The project's task, picked from `akte tasks`, e.g. image-segmentation/semantic-segmentation."),
    ] = None,
    profile: Annotated[
        Optional[str],
        typer.Option(help="Task profile from `akte profiles` (default: the task's own), e.g. quantization."),
    ] = None,
    prefix: Annotated[Optional[str], typer.Option(help="Folder inside the bucket (default: akte).")] = None,
    storage: Annotated[
        Optional[Storage], typer.Option(help="s3 (AWS or S3-compatible) or azure (Azure Blob Storage).", case_sensitive=False)
    ] = None,
    aws_profile: Annotated[Optional[str], typer.Option(help="AWS profile to use.")] = None,
    region: Annotated[Optional[str], typer.Option(help="AWS region of the bucket.")] = None,
    endpoint_url: Annotated[
        Optional[str], typer.Option(help="S3-compatible endpoint (MinIO, R2, ...), or an Azure blob endpoint.")
    ] = None,
    azure_account: Annotated[Optional[str], typer.Option(help="Azure storage account (with --storage azure).")] = None,
    global_: Annotated[
        bool,
        typer.Option(
            "--global",
            help="Set up this machine: where the runs go, and the key to push them. In a terminal, akte asks.",
        ),
    ] = False,
    check: Annotated[bool, typer.Option(help="Check the bucket and the project's registered task.")] = True,
) -> None:
    """Set up this folder as a project with its task (or, with --global, where this machine keeps the runs)."""
    values: dict[str, Any] = {
        "bucket": bucket,
        "prefix": prefix,
        "storage": storage.value if storage else None,
        "aws_profile": aws_profile,
        "region": region,
        "endpoint_url": endpoint_url,
        "azure_account": azure_account,
    }
    if global_:
        if project or task or profile:
            raise VaultError("project, task and profile are per folder: run `akte init --task TASK` there")
        # With no flags, akte asks. Flags are for scripts, and the key then comes from the environment.
        asked = _interactive() and all(v is None for v in values.values())
        drop: tuple[str, ...] = ()
        if asked:
            values, drop = _ask_storage(load_settings())
        path = write_settings(global_config_path(), values, remove=drop)
        out.print(f"wrote {escape(str(path))}")
        settings = load_settings()
        if settings.bucket:  # with flags, akte asks only for a missing key
            _setup_key(settings, ask=_interactive(), replace=asked, check=check, save_region=True)
        return

    project_file = Path.cwd() / PROJECT_FILE
    existing = read_settings_file(project_file)
    name = project or str(existing.get("project") or Path.cwd().name)  # re-running init keeps the name
    if not utils.PROJECT_NAME.match(name):
        raise VaultError(f"invalid project name {name!r}: pass --project with letters, digits, '.', '_' or '-'")
    task_ref = task or existing.get("task")
    if task_ref:
        task_ref = task_catalog.ref(task_catalog.describe(str(task_ref)))  # checks it's in the catalog
    profile_ref = profile or existing.get("profile")

    settings = load_settings(**values, project=name, task=task_ref, profile=profile_ref)
    registered = None
    if check and settings.bucket:
        if _interactive() and not _key_in_use(settings)[0]:
            _setup_key(settings, ask=True, replace=False)
        vault = Vault(settings)
        vault.store.check()
        out.print(f"[green]ok:[/] {_where(settings)} is reachable")
        registered = vault.registration(name)
        if registered:
            registered_ref = task_catalog.ref(registered["task"])
            if task_ref and task_ref != registered_ref:
                raise VaultError(
                    f"project {name!r} is already registered as task {registered_ref!r}. A project's task "
                    f"can't change: use a new project name for {task_ref!r}."
                )
            task_ref = registered_ref
            registered_profile = str(registered.get("profile") or "").split("@")[0]
            if registered_profile:
                if profile_ref and str(profile_ref).split("@")[0] != registered_profile:
                    raise VaultError(
                        f"project {name!r} is registered with profile {registered_profile!r}. A project's "
                        "profile can't change: use a new project name."
                    )
                profile_ref = registered_profile
    if not task_ref:
        raise VaultError("choose this project's task with --task (list them with `akte tasks`)")
    chosen, subtask = task_catalog.resolve(task_ref)
    chosen_profile = profile_catalog.resolve(str(profile_ref) if profile_ref else None, chosen.id)
    if chosen_profile.requires.get("subtask") and not subtask:
        raise VaultError(
            f"profile {chosen_profile.id!r} needs a subtask: --task {chosen.id}/SUBTASK "
            f"(one of: {', '.join(chosen.subtasks)})"
        )

    path = write_settings(project_file, {**values, "project": name, "task": task_ref, "profile": chosen_profile.id})
    out.print(f"wrote {escape(str(path))}")
    out.print(
        f"project {name}: {escape(chosen.name)}" + (f" / {escape(chosen.subtasks[subtask])}" if subtask else "")
        + f", profile {chosen_profile.key}"
    )
    definition_file = Path.cwd() / DEFINITION_FILE
    registered_form = ((registered or {}).get("definition") or {}).get("form")
    if not definition_file.exists() and registered_form:
        version = registered["definition"].get("version")
        header = f"# Pulled from the bucket: project {name}'s registered definition, version {version}.\n"
        definition_file.write_text(header + yaml.safe_dump(registered_form, sort_keys=False, allow_unicode=True))
        out.print(f"wrote {DEFINITION_FILE} from the project's registered definition (version {version})")
    elif not definition_file.exists():
        definition_file.write_text(profile_catalog.template(chosen_profile, "project"))
        out.print(f"wrote {DEFINITION_FILE}: fill it in, then run `akte check`")
    else:
        _, problems = check_folder(load_settings(**values, project=name, task=task_ref, profile=chosen_profile.id))
        if problems:
            out.print(f"[yellow]{DEFINITION_FILE} has {len(problems)} problem(s):[/] run `akte check` for details")
        else:
            out.print(f"[green]ok:[/] {DEFINITION_FILE} meets {chosen_profile.key}")
    out.print(f"each build needs a build.yaml: `akte profiles template {chosen_profile.id} --build`")
    if not settings.bucket:
        out.print("[yellow]no bucket set yet:[/] run `akte init --global`")


@app.command()
@friendly_errors
def logout(
    storage: Annotated[
        Optional[Storage], typer.Argument(help="s3 or azure: delete only that key (default: both).", case_sensitive=False)
    ] = None,
) -> None:
    """Delete the keys that akte saved on this machine. The bucket stays set."""
    clouds = {Storage.s3: ("aws",), Storage.azure: ("azure",)}.get(storage, ("aws", "azure"))
    deleted = credentials.forget(clouds)
    for what in deleted:
        out.print(f"deleted {escape(what)}")
    if not deleted:
        out.print("no saved key to delete")
    # Keys in the environment or in ~/.aws are not akte's to delete. Name them, so that nobody
    # thinks this machine can no longer reach the bucket when it still can.
    settings = load_settings()
    if ("azure" if _is_azure(settings) else "aws") in clouds:
        found = _key_in_use(settings)[0]
        if found:
            out.print(f"[yellow]note:[/] akte can still use {escape(found)}. Logout deletes only the keys that akte saved.")


@app.command()
@friendly_errors
def push(
    model: Annotated[
        Optional[list[Path]], typer.Option("--model", "-M", exists=True, help="Model file or folder (repeatable).")
    ] = None,
    config: Annotated[
        Optional[list[Path]],
        typer.Option("--config", "-c", exists=True, help="Config file or folder; YAML/JSON/TOML become params."),
    ] = None,
    metrics: Annotated[
        Optional[Path],
        typer.Option("--metrics", exists=True, dir_okay=False, help="JSON/YAML/TOML results file; numbers become metrics."),
    ] = None,
    metric: Annotated[Optional[list[str]], typer.Option("--metric", help="One metric, KEY=VALUE (repeatable).")] = None,
    data: Annotated[
        Optional[list[Path]],
        typer.Option("--data", "-d", exists=True, help="Dataset file or folder; each file is stored once, by content."),
    ] = None,
    extra: Annotated[
        Optional[list[Path]], typer.Option("--extra", "-e", exists=True, help="Anything else: plots, logs, notebooks.")
    ] = None,
    build: Annotated[
        Optional[Path],
        typer.Option("--build", "-b", exists=True, dir_okay=False, help="This build's build.yaml (see `akte profiles template`)."),
    ] = None,
    tag: Annotated[Optional[list[str]], typer.Option("--tag", "-t", help="Label, KEY=VALUE (repeatable).")] = None,
    message: Annotated[str, typer.Option("--message", "-m", help="What's different about this run.")] = "",
    alias: Annotated[
        Optional[list[str]], typer.Option("--alias", "-a", help="Point an alias at this run, e.g. -a candidate.")
    ] = None,
    no_git: Annotated[bool, typer.Option("--no-git", help="Don't record the git commit and diff.")] = False,
    no_env: Annotated[bool, typer.Option("--no-env", help="Don't attach lockfiles found in this folder.")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would be uploaded; upload nothing.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Only print the run id.")] = False,
    project: Project = None,
) -> None:
    """Save a training run: model, configs, metrics, data and extras."""
    for name in alias or []:
        Vault.check_alias_name(name)
    vault = _vault()
    plan = vault.plan_push(
        project=project,
        models=model,
        configs=config,
        extras=extra,
        data=data,
        metrics_file=metrics,
        metrics=utils.parse_pairs(metric, what="--metric", numeric=True),
        build=build,
        tags=utils.parse_pairs(tag, what="--tag"),
        message=message,
        capture_git=not no_git,
        capture_env=not no_env,
    )
    for warning in plan.warnings:
        err.print(f"[yellow]warning:[/] {escape(warning)}")

    m = plan.manifest
    summary = f"{_count(len(m.files), 'file')} ({_human(m.size)})"
    if m.data:
        summary += f" + {_count(len(m.data), 'data file')} ({_human(m.data_size)}, {plan.new_blobs} new)"
    if dry_run:
        table = _table("kind", "file", "size")
        for f in m.files[:MAX_ROWS]:
            table.add_row(f.kind, Text(f.path), _human(f.size))
        out.print(table)
        if len(m.files) > MAX_ROWS:
            out.print(f"[dim]... and {len(m.files) - MAX_ROWS} more files[/]")
        out.print(f"dry run: would push {summary} to project {m.project}; nothing was uploaded")
        return

    if not quiet:
        out.print(f"pushing run {m.run_id} to {m.project}: {summary}")
    with _progress("uploading", plan.upload_bytes, disable=quiet) as advance:
        vault.execute_push(plan, aliases=alias or [], callback=advance)
    if quiet:
        print(m.run_id)
    else:
        out.print(f"[green]pushed[/] {m.run_id}" + (f" (alias: {', '.join(alias)})" if alias else ""))


@app.command("ls")
@friendly_errors
def list_runs(
    project: Project = None,
    limit: Annotated[int, typer.Option("--limit", "-n", help="How many runs to show.")] = 20,
    sort: Annotated[Optional[str], typer.Option("--sort", "-s", help="Rank by this metric, highest first.")] = None,
    asc: Annotated[bool, typer.Option("--asc", help="With --sort: lowest first (losses, errors).")] = False,
    where: Annotated[
        Optional[list[str]], typer.Option("--where", "-w", help="Only runs tagged KEY=VALUE (repeatable).")
    ] = None,
    metrics: Annotated[Optional[str], typer.Option("--metrics", help="Comma-separated metric columns to show.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the manifests as JSON.")] = False,
) -> None:
    """List runs, newest first (or ranked by a metric)."""
    vault = _vault()
    runs = vault.runs(project)
    for key, value in utils.parse_pairs(where, what="--where").items():
        runs = [r for r in runs if r.tags.get(key) == value]
    if sort:
        ranked = sorted((r for r in runs if sort in r.metrics), key=lambda r: r.metrics[sort], reverse=not asc)
        runs = ranked + [r for r in runs if sort not in r.metrics]
    runs = runs[:limit]
    if as_json:
        print(json.dumps([r.to_dict() for r in runs], indent=2))
        return
    if not runs:
        out.print(f"no runs in project {vault.project_name(project)} yet")
        return

    primary = sort or (vault.definition(project) or {}).get("primary_metric")
    columns = [c.strip() for c in metrics.split(",") if c.strip()] if metrics else _pick_metrics(runs, primary)
    names = _aliases_by_run(vault, project)
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")
    table.add_column("run", style="cyan", no_wrap=True)
    table.add_column("created", no_wrap=True)
    table.add_column("aliases", style="green")
    table.add_column("message", max_width=40, no_wrap=True, overflow="ellipsis")
    for column in columns:
        table.add_column(Text(column), justify="right")
    for r in runs:
        table.add_row(
            r.run_id,
            _local(r.created_at),
            ", ".join(names.get(r.run_id, [])),
            Text(r.message),
            *(_fmt(r.metrics.get(c), metric=True) for c in columns),
        )
    out.print(table)


@app.command()
@friendly_errors
def show(
    ref: Ref = "latest",
    project: Project = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the raw manifest.")] = False,
) -> None:
    """Show everything recorded for one run."""
    vault = _vault()
    m = vault.get(ref, project)
    if as_json:
        print(m.to_json())
        return

    names = _aliases_by_run(vault, project).get(m.run_id, [])
    info = Table.grid(padding=(0, 2))
    info.add_column(style="bold")
    info.add_column()
    info.add_row("run", Text(m.run_id + (f"  ({', '.join(names)})" if names else "")))
    info.add_row("project", Text(m.project))
    if m.task:
        info.add_row("task", Text(task_catalog.ref(m.task)))
    if m.profile:
        version = (m.definition or {}).get("version")
        info.add_row("profile", Text(m.profile + (f", {DEFINITION_FILE} version {version}" if version else "")))
    info.add_row("created", Text(f"{_local(m.created_at)} by {m.user}@{m.host}"))
    if m.message:
        info.add_row("message", Text(m.message))
    if m.tags:
        info.add_row("tags", Text(", ".join(f"{k}={v}" for k, v in m.tags.items())))
    if m.git:
        state = " (uncommitted changes: see git/diff.patch)" if m.git.get("dirty") else ""
        info.add_row("git", Text(f"{str(m.git.get('commit'))[:10]} on {m.git.get('branch')}{state}"))
    if m.data:
        info.add_row(
            "data", Text(f"{_count(len(m.data), 'file')}, {_human(m.data_size)}, fingerprint {str(m.data_fingerprint)[:12]}")
        )
    out.print(info)
    _print_pairs("metrics", m.metrics, metric=True)
    _print_pairs("build", utils.flatten(m.build) if m.build else {})
    _print_pairs("params", m.params)
    files = _table("kind", "file", "size")
    for f in m.files[:MAX_ROWS]:
        files.add_row(f.kind, Text(f.path), _human(f.size))
    out.print(files)
    if len(m.files) > MAX_ROWS:
        out.print(f"[dim]... and {len(m.files) - MAX_ROWS} more files (see --json)[/]")


@app.command()
@friendly_errors
def compare(
    refs: Annotated[list[str], typer.Argument(help="Two or more runs or aliases, e.g. production latest.")],
    project: Project = None,
    show_all: Annotated[bool, typer.Option("--all", help="Also show params that are the same in every run.")] = False,
) -> None:
    """Compare runs side by side (metric changes are relative to the first run)."""
    if len(refs) < 2:
        raise VaultError("give at least two runs to compare")
    vault = _vault()
    runs = [vault.get(ref, project) for ref in refs]
    base = runs[0]

    table = Table(box=box.SIMPLE_HEAD, header_style="bold")
    table.add_column("")
    for ref, run in zip(refs, runs):
        header = Text(run.run_id, style="cyan")
        if ref != run.run_id:
            header.append(f"\n{ref}", style="dim")
        table.add_column(header, justify="right")

    table.add_row(Text("metrics", style="bold"))
    metric_keys = sorted(set().union(*(r.metrics for r in runs)))
    for key in metric_keys:
        cells = []
        for run in runs:
            value, base_value = run.metrics.get(key), base.metrics.get(key)
            cell = Text(_fmt(value, metric=True))
            if run is not base and value is not None and base_value is not None and value != base_value:
                cell.append(f" ({value - base_value:+.3g})", style="dim")
            cells.append(cell)
        table.add_row(Text(key), *cells)
    if not metric_keys:
        table.add_row(Text("(none)", style="dim"))

    table.add_section()
    table.add_row(Text("params" if show_all else "params that differ", style="bold"))
    settings_of = [{**r.params, **{f"build.{k}": v for k, v in utils.flatten(r.build or {}).items()}} for r in runs]
    param_keys = sorted(set().union(*settings_of))
    shown = [
        k for k in param_keys if show_all or len({json.dumps(s.get(k), sort_keys=True) for s in settings_of}) > 1
    ]
    for key in shown:
        table.add_row(Text(key), *(Text(_fmt(s.get(key))) for s in settings_of))
    if not shown:
        table.add_row(Text("(none)", style="dim"))

    table.add_section()
    table.add_row("data", *(Text((r.data_fingerprint or "-")[:12]) for r in runs))
    table.add_row(
        "code", *(Text(str(r.git.get("commit", "-"))[:10] + ("*" if r.git.get("dirty") else "")) for r in runs)
    )
    out.print(table)
    if any(r.git.get("dirty") for r in runs):
        out.print("[dim]* = had uncommitted changes (see git/diff.patch)[/]")
    definitions = {(r.profile, (r.definition or {}).get("version")) for r in runs}
    if len(definitions) > 1:
        versions = ", ".join(f"{p or 'no profile'} v{v}" for p, v in sorted(definitions, key=str))
        out.print(f"[yellow]note:[/] these builds used different project definitions ({escape(versions)}), so scores may not be comparable")


@app.command()
@friendly_errors
def pull(
    ref: Ref = "latest",
    dest: Annotated[
        Optional[Path], typer.Option("--dest", "-o", help="Folder to download into (default: ./<run_id>).")
    ] = None,
    only: Annotated[
        Optional[list[str]], typer.Option("--only", help=f"Only these kinds of files: {', '.join(utils.KINDS)}.")
    ] = None,
    with_data: Annotated[bool, typer.Option("--with-data", help="Also download the dataset.")] = False,
    project: Project = None,
) -> None:
    """Download a run, verifying every file's checksum."""
    unknown = set(only or []) - set(utils.KINDS)
    if unknown:
        raise VaultError(f"unknown kind {', '.join(sorted(unknown))}: choose from {', '.join(utils.KINDS)}")
    vault = _vault()
    m = vault.get(ref, project)
    target = dest or Path(m.run_id)
    total = sum(f.size for f in m.files if not only or f.kind in only) + (m.data_size if with_data else 0)
    with _progress("downloading", total) as advance:
        vault.pull(m, target, kinds=only, with_data=with_data, callback=advance)
    out.print(f"[green]pulled[/] {m.run_id} into {escape(str(target))}")


@app.command()
@friendly_errors
def projects() -> None:
    """List the projects in the bucket and their tasks."""
    vault = _vault()
    names = vault.projects()
    if not names:
        out.print("no projects yet")
        return
    table = _table("project", "task")
    for name in names:
        registered = vault.registration(name)
        table.add_row(Text(name), Text(task_catalog.ref(registered["task"]) if registered else "-"))
    out.print(table)


@alias_app.command("set")
@friendly_errors
def alias_set(
    name: Annotated[str, typer.Argument(help="Alias name, e.g. production.")],
    ref: Ref = "latest",
    project: Project = None,
) -> None:
    """Point an alias at a run, e.g. `akte alias set production latest`."""
    run_id = _vault().set_alias(name, ref, project)
    out.print(f"{name} -> {run_id}")


@alias_app.command("ls")
@friendly_errors
def alias_ls(project: Project = None) -> None:
    """List aliases and the runs they point to."""
    found = _vault().aliases(project)
    if not found:
        out.print("no aliases yet")
        return
    table = _table("alias", "run", "set at", "by")
    for name, record in sorted(found.items()):
        table.add_row(
            name, record.get("run_id", "?"), _local(record.get("set_at", "")), Text(str(record.get("set_by", "")))
        )
    out.print(table)


@alias_app.command("rm")
@friendly_errors
def alias_rm(name: Annotated[str, typer.Argument(help="Alias to delete.")], project: Project = None) -> None:
    """Delete an alias (the run itself is kept)."""
    _vault().remove_alias(name, project)
    out.print(f"removed alias {name}")


# -- datasets ----------------------------------------------------------------------

StoredRef = Annotated[
    str, typer.Argument(help="name@version, a name (its newest version), or a fingerprint or a unique start of one.")
]


def _dataset_json(dataset: Dataset, files: Optional[list[Any]] = None) -> dict[str, Any]:
    record = {"label": dataset.label, "runs": dataset.runs, **asdict(dataset)}
    if files is not None:
        record["file_list"] = [asdict(f) for f in files]
    return record


@datasets_app.callback(invoke_without_command=True)
@friendly_errors
def datasets_list(
    ctx: typer.Context,
    project: Annotated[
        Optional[str], typer.Option("--project", "-p", help="Only the datasets this project's runs used (default: all).")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the datasets as JSON.")] = False,
) -> None:
    """List the datasets in the bucket and the ones runs name by source, with the runs that used them."""
    if ctx.invoked_subcommand is not None:
        return
    found = _vault().datasets(project)
    if as_json:
        print(json.dumps([_dataset_json(d) for d in found], indent=2))
        return
    if not found:
        out.print("no datasets yet")
        return
    table = _table("dataset", "kind", "fingerprint", "revision", "files", "size", "runs", "last used")
    for d in found[:MAX_ROWS]:
        table.add_row(
            Text(d.label, style="cyan"),
            d.kind,
            Text((d.fingerprint or "-")[:12]),
            Text(d.revision or "-"),
            _fmt(d.files),
            "-" if d.size is None else _human(d.size),
            str(d.runs),
            _local(d.last_activity) if d.last_activity else "-",
        )
    out.print(table)
    if len(found) > MAX_ROWS:
        out.print(f"[dim]... and {len(found) - MAX_ROWS} more datasets (see --json)[/]")
    out.print("Details: akte datasets show DATASET. A build names a stored dataset as akte:<name>@<version>.")


@datasets_app.command("show")
@friendly_errors
def datasets_show(
    ref: Annotated[str, typer.Argument(help="A stored dataset (name@version, name, fingerprint) or a source such as hf:org/name.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the datasets as JSON, with every file.")] = False,
) -> None:
    """Show a dataset: its versions, its files and the runs that used it."""
    vault = _vault()
    found = vault.find_datasets(ref)
    files = {d.fingerprint: vault.dataset_files(d.fingerprint) for d in found if d.fingerprint}
    if as_json:
        print(json.dumps([_dataset_json(d, files.get(d.fingerprint)) for d in found], indent=2))
        return
    for d in found:
        info = Table.grid(padding=(0, 2))
        info.add_column(style="bold")
        info.add_column()
        info.add_row("dataset", Text(d.label))
        info.add_row("kind", "stored in the bucket" if d.kind == "stored" else "named by source (not stored)")
        if d.fingerprint:
            info.add_row("fingerprint", Text(d.fingerprint))
        if d.source:
            info.add_row("source", Text(d.source))
            info.add_row("revision", Text(d.revision or "-"))
        for v in d.versions:
            note = f": {v.message}" if v.message else ""
            info.add_row("version", Text(f"{v.ref}, {_local(v.created_at)} by {v.created_by}{note}"))
        if d.files is not None:
            info.add_row("files", Text(f"{d.files} ({_human(d.size or 0)})"))
        info.add_row("runs", Text(str(d.runs)))
        out.print(info)
        if d.uses:
            uses = _table("project", "run", "created", "used as", "split")
            for u in d.uses[:MAX_ROWS]:
                uses.add_row(Text(u.project), Text(u.run_id, style="cyan"), _local(u.created_at), Text(u.role), Text(u.split or "-"))
            out.print(uses)
            if len(d.uses) > MAX_ROWS:
                out.print(f"[dim]... and {len(d.uses) - MAX_ROWS} more runs (see --json)[/]")
        listing = files.get(d.fingerprint) or []
        if listing:
            table = _table("file", "size")
            for f in listing[:MAX_ROWS]:
                table.add_row(Text(f.path), _human(f.size))
            out.print(table)
            if len(listing) > MAX_ROWS:
                out.print(f"[dim]... and {len(listing) - MAX_ROWS} more files (see --json)[/]")


@datasets_app.command("pull")
@friendly_errors
def datasets_pull(
    ref: StoredRef,
    dest: Annotated[
        Optional[Path], typer.Option("--dest", "-o", help="Folder to download into (default: one named after REF).")
    ] = None,
) -> None:
    """Download a stored dataset, verifying every file's checksum."""
    vault = _vault()
    fingerprint = vault.resolve_dataset(ref)
    files = vault.dataset_files(fingerprint)
    target = dest or Path(ref.removeprefix("akte:").replace("@", "-"))
    with _progress("downloading", sum(f.size for f in files)) as advance:
        vault.pull_dataset(fingerprint, target, callback=advance)
    out.print(f"[green]pulled[/] {_count(len(files), 'file')} of {escape(ref)} into {escape(str(target))}")


@datasets_app.command("push")
@friendly_errors
def datasets_push(
    paths: Annotated[list[Path], typer.Argument(exists=True, help="Dataset files or folders.")],
    name: Annotated[str, typer.Option("--name", "-n", help="Dataset name, e.g. cylinder-kh.")],
    version: Annotated[
        Optional[str], typer.Option("--version", help="Version label (default: the next of v1, v2, ...).")
    ] = None,
    message: Annotated[str, typer.Option("--message", "-m", help="What this version contains.")] = "",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would be uploaded; upload nothing.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Only print name@version.")] = False,
) -> None:
    """Store a dataset in the bucket under a name and a version, without a run."""
    vault = _vault()
    plan = vault.plan_dataset_push(paths, name=name, version=version, message=message)
    v = plan.version
    if plan.unchanged:
        if quiet:
            print(v.ref)
        else:
            out.print(f"unchanged: {v.ref} already has exactly these files")
        return
    summary = f"{_count(len(plan.entries), 'file')} ({_human(v.size)}, {plan.new_blobs} new)"
    if dry_run:
        out.print(f"dry run: would push {summary} as {v.ref}; nothing was uploaded")
        return
    if not quiet:
        out.print(f"pushing dataset {v.ref}: {summary}")
    with _progress("uploading", plan.upload_bytes, disable=quiet) as advance:
        vault.execute_dataset_push(plan, callback=advance)
    if quiet:
        print(v.ref)
    else:
        out.print(f"[green]pushed[/] {v.ref} (fingerprint {v.fingerprint[:12]}). Name it in build.yaml as akte:{v.ref}")


# -- task catalog ------------------------------------------------------------------


def _matches(task: task_catalog.Task, text: str) -> bool:
    text = text.lower()
    return any(text in field.lower() for field in (task.id, task.name, *task.subtasks, *task.subtasks.values()))


def _spec_fields(schema: Optional[dict[str, Any]]) -> list[tuple[str, str]]:
    """Flatten one of Hugging Face's inference JSON Schemas into (field, description) rows."""
    if not schema:
        return []
    defs = schema.get("$defs", {})

    def resolve(node: dict[str, Any]) -> dict[str, Any]:
        ref = node.get("$ref", "")
        return defs.get(ref.split("/")[-1], node) if ref.startswith("#/$defs/") else node

    node = resolve(schema)
    if node.get("type") == "array" and isinstance(node.get("items"), dict):
        node = resolve(node["items"])
    rows = []
    for name, prop in node.get("properties", {}).items():
        target = resolve(prop)
        if name == "parameters" and target.get("properties"):
            rows += [(f"parameters.{p}", sub.get("description", "")) for p, sub in target["properties"].items()]
        else:
            rows.append((name, prop.get("description") or target.get("description", "")))
    return rows


@tasks_app.callback(invoke_without_command=True)
@friendly_errors
def tasks_list(
    ctx: typer.Context,
    modality: Annotated[
        Optional[str], typer.Option("--modality", "-m", help="Only this modality: cv, nlp, audio, multimodal, ...")
    ] = None,
    search: Annotated[
        Optional[str], typer.Option("--search", "-s", help="Only tasks whose id, name or subtasks contain this text.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the tasks as JSON.")] = False,
) -> None:
    """List the tasks a project can pick from. `akte tasks show TASK` gives the details."""
    if ctx.invoked_subcommand is not None:
        return
    labels = task_catalog.modalities()
    if modality and modality not in labels:
        raise VaultError(f"unknown modality {modality!r}: choose from {', '.join(labels)}")
    found = [
        t
        for t in task_catalog.all_tasks()
        if (not modality or t.modality == modality) and (not search or _matches(t, search))
    ]
    if as_json:
        print(json.dumps([asdict(t) for t in found], indent=2))
        return
    if not found:
        out.print("no tasks match")
        return
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")
    table.add_column("task", style="cyan", no_wrap=True)
    table.add_column("name")
    table.add_column("subtasks")
    for key, label in labels.items():
        group = [t for t in found if t.modality == key]
        if not group:
            continue
        if table.rows:
            table.add_section()
        table.add_row(Text(label, style="bold"))
        for t in group:
            table.add_row(t.id, Text(t.name), Text(", ".join(t.subtasks)))
    out.print(table)
    out.print(f"{_count(len(found), 'task')} from {task_catalog.source()}. Details: akte tasks show TASK")


@tasks_app.command("show")
@friendly_errors
def tasks_show(
    task: Annotated[str, typer.Argument(help="Task id, e.g. image-segmentation.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the task and its specs as JSON.")] = False,
) -> None:
    """Show one task: subtasks, suggested metrics, and its inference input and output."""
    chosen, _ = task_catalog.resolve(task)
    if as_json:
        details = asdict(chosen)
        details["input_spec"] = task_catalog.spec(chosen, "input")
        details["output_spec"] = task_catalog.spec(chosen, "output")
        print(json.dumps(details, indent=2))
        return
    modality = task_catalog.modalities().get(chosen.modality, chosen.modality)
    out.print(Text.assemble((chosen.name, "bold"), f"  {chosen.id}, {modality}"))
    if chosen.summary:
        out.print(Text(chosen.summary))
    else:
        out.print("[dim]Hugging Face has no description for this task yet.[/]")
    info = Table.grid(padding=(0, 2))
    info.add_column(style="bold")
    info.add_column()
    info.add_row("subtasks", Text(", ".join(chosen.subtasks) or "none"))
    info.add_row("libraries", Text(", ".join(chosen.libraries) or "-"))
    if chosen.example_datasets:
        info.add_row("example datasets", Text(", ".join(chosen.example_datasets[:5])))
    out.print(info)
    if chosen.metrics:
        table = _table("suggested metric", "what it measures")
        for metric in chosen.metrics:
            table.add_row(Text(metric["name"]), Text(metric["description"]))
        out.print(table)
    for which in ("input", "output"):
        fields = _spec_fields(task_catalog.spec(chosen, which))
        if fields:
            table = _table(f"inference {which}", "description")
            for name, description in fields:
                table.add_row(Text(name), Text(description))
            out.print(table)
    narrower = f"  (or {chosen.id}/SUBTASK)" if chosen.subtasks else ""
    out.print(f"use it: akte init --task {chosen.id}{narrower}")


# -- profiles ------------------------------------------------------------------------


def _bound(value: Optional[float]) -> str:
    return "any" if value is None else f"{value:g}"


def _requirement_lines(profile: profile_catalog.Profile) -> list[str]:
    rules = profile.requires
    lines = []
    if rules.get("subtask"):
        lines.append("the project must pick a subtask")
    if rules.get("metrics"):
        lines.append("required on the primary eval set: " + ", ".join(rules["metrics"]))
    for field, options in (rules.get("by") or {}).items():
        for value, metric_ids in options.items():
            lines.append(f"required on the primary eval set when {field} is {str(value).lower()}: {', '.join(metric_ids)}")
    if rules.get("model_metrics"):
        lines.append("required for every build: " + ", ".join(f"model.{m}" for m in rules["model_metrics"]))
    if rules.get("baseline"):
        lines.append("akte.yaml must give the base model's score for every eval metric (baseline)")
    for build_key, project_key in rules.get("match_keys") or []:
        lines.append(f"build.yaml {build_key} needs one entry per {project_key} in akte.yaml")
    lines.append("plus every metric listed under eval_sets in akte.yaml (per-class metrics for every class)")
    return lines


@profiles_app.callback(invoke_without_command=True)
@friendly_errors
def profiles_list(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Print the profiles as JSON.")] = False,
) -> None:
    """List the profiles a project can pick. `akte profiles show ID` gives the details."""
    if ctx.invoked_subcommand is not None:
        return
    found = profile_catalog.all_profiles()
    if as_json:
        print(json.dumps([{"id": p.id, "version": p.version, "tasks": list(p.tasks), "title": p.title,
                           "metrics": list(p.metrics)} for p in found], indent=2))
        return
    table = _table("profile", "for tasks", "covers")
    for p in found:
        table.add_row(Text(p.key, style="cyan"), Text(", ".join(p.tasks).replace("*", "any task")), Text(p.title))
    out.print(table)
    out.print("A project uses its task's profile by default; pick another with `akte init --profile ID`.")


@profiles_app.command("show")
@friendly_errors
def profiles_show(
    profile_id: Annotated[str, typer.Argument(help="Profile id, e.g. object-detection.")],
    example: Annotated[bool, typer.Option("--example", help="Print a filled-in example instead.")] = False,
) -> None:
    """Show a profile: its metrics, what every build must report, and its two forms."""
    profile = profile_catalog.get(profile_id)
    if example:
        sample = {"akte.yaml": profile.example.get("project"), "build.yaml": profile.example.get("build"),
                  "metrics": profile.example.get("metrics")}
        print(yaml.safe_dump(sample, sort_keys=False, allow_unicode=True), end="")
        return
    out.print(Text.assemble((profile.title, "bold"), f"  {profile.key}, for {', '.join(profile.tasks).replace('*', 'any task')}"))
    out.print(Text(profile.description))
    if profile.metrics:
        table = _table("metric", "name", "better", "range", "reported")
        for metric in profile.metrics.values():
            reported = "per build, as model.<id>" if metric.scope == "model" else (f"per {metric.per.replace('_', ' ')}" if metric.per else "per eval set")
            table.add_row(Text(metric.id, style="cyan"), Text(metric.name), "higher" if metric.goal == "max" else "lower",
                          f"{_bound(metric.low)} to {_bound(metric.high)}", reported)
        out.print(table)
    else:
        out.print("[dim]metrics: each project defines its own in akte.yaml (metric_definitions)[/]")
    for line in _requirement_lines(profile):
        out.print(Text("- " + line))
    out.print(Text("\nakte.yaml, once per project:", style="bold"))
    out.print(Text(profile_catalog.template(profile, "project")))
    out.print(Text("build.yaml, written for every build:", style="bold"))
    out.print(Text(profile_catalog.template(profile, "build")))


@profiles_app.command("template")
@friendly_errors
def profiles_template(
    profile_id: Annotated[str, typer.Argument(help="Profile id, e.g. quantization.")],
    build: Annotated[bool, typer.Option("--build", help="Print the build form (build.yaml) instead.")] = False,
) -> None:
    """Print an empty form to fill in: akte.yaml, or with --build, build.yaml."""
    print(profile_catalog.template(profile_catalog.get(profile_id), "build" if build else "project"), end="")


@app.command("check")
@friendly_errors
def check_command(
    build: Annotated[
        Optional[Path], typer.Option("--build", "-b", exists=True, dir_okay=False, help="Also check this build.yaml.")
    ] = None,
    metrics: Annotated[
        Optional[Path], typer.Option("--metrics", exists=True, dir_okay=False, help="Also check this metrics file.")
    ] = None,
    metric: Annotated[Optional[list[str]], typer.Option("--metric", help="Also check KEY=VALUE metrics.")] = None,
) -> None:
    """Check akte.yaml, and optionally a build's build.yaml and metrics, against the profile. No upload."""
    with_metrics = bool(metrics or metric)
    profile, problems = check_folder(
        load_settings(),
        build=build,
        metrics=read_metrics(metrics, utils.parse_pairs(metric, what="--metric", numeric=True)) if with_metrics else None,
        check_build=build is not None,
        check_metrics=with_metrics,
    )
    if problems:
        err.print(f"[red]{len(problems)} problem(s) against {profile.key}:[/]")
        for problem in problems:
            err.print(Text("  - " + problem))
        raise typer.Exit(1)
    checked = ", ".join(["akte.yaml"] + (["build.yaml"] if build else []) + (["metrics"] if with_metrics else []))
    out.print(f"[green]ok:[/] {checked} meet {profile.key}")
