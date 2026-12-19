"""The task catalog: the fixed list of tasks a project picks from.

It is Hugging Face's task list (the @huggingface/tasks package), bundled in
data/hf_tasks.json and refreshed with scripts/update_hf_catalog.mjs. Task ids
are the Hub's pipeline_tag values, so they match model cards there.

A project picks one task, optionally narrowed to one of its subtasks
("image-segmentation/semantic-segmentation"). Nobody defines new tasks.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

from akte.errors import VaultError

_DATA = files("akte") / "data"


@dataclass(frozen=True)
class Task:
    id: str
    name: str
    modality: str
    subtasks: dict[str, str]  # subtask id -> display name
    summary: str
    metrics: list[dict[str, str]]  # metrics Hugging Face suggests: name + description
    libraries: list[str]
    example_datasets: list[str]
    example_models: list[str]
    spec: dict[str, str] | None  # paths of the inference input/output JSON Schemas
    hidden_on_hub: bool
    has_task_page: bool


@lru_cache(maxsize=1)
def _catalog() -> dict[str, Any]:
    return json.loads((_DATA / "hf_tasks.json").read_text(encoding="utf-8"))


def _task(task_id: str, data: dict[str, Any]) -> Task:
    return Task(
        id=task_id,
        name=data["name"],
        modality=data["modality"],
        subtasks={s["id"]: s["name"] for s in data["subtasks"]},
        summary=data["summary"],
        metrics=data["metrics"],
        libraries=data["libraries"],
        example_datasets=data["example_datasets"],
        example_models=data["example_models"],
        spec=data["spec"],
        hidden_on_hub=data["hidden_on_hub"],
        has_task_page=data["has_task_page"],
    )


def source() -> str:
    """Where the catalog came from, e.g. '@huggingface/tasks@0.22.67'."""
    info = _catalog()["source"]
    return f"{info['package']}@{info['version']}"


def modalities() -> dict[str, str]:
    """Modality id -> label, in Hugging Face's order (e.g. 'cv' -> 'Computer Vision')."""
    return dict(_catalog()["modalities"])


def all_tasks() -> list[Task]:
    """Every task, in Hugging Face's order."""
    return [_task(task_id, data) for task_id, data in _catalog()["tasks"].items()]


def get(task_id: str) -> Task:
    catalog = _catalog()["tasks"]
    if task_id not in catalog:
        close = difflib.get_close_matches(task_id, list(catalog), n=3, cutoff=0.5)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise VaultError(f"unknown task {task_id!r}{hint} (list them with `akte tasks`)")
    return _task(task_id, catalog[task_id])


def resolve(ref: str) -> tuple[Task, str | None]:
    """'image-segmentation' or 'image-segmentation/semantic-segmentation' -> (task, subtask)."""
    task_id, _, subtask = ref.strip().partition("/")
    task = get(task_id)
    if subtask and subtask not in task.subtasks:
        options = ", ".join(task.subtasks) if task.subtasks else "it has none"
        raise VaultError(f"task {task_id!r} has no subtask {subtask!r} (choose from: {options})")
    return task, subtask or None


def describe(ref: str) -> dict[str, Any]:
    """The record stored in every manifest and in the project's registration."""
    task, subtask = resolve(ref)
    return {"id": task.id, "subtask": subtask, "catalog": source()}


def ref(record: dict[str, Any]) -> str:
    """{'id': 'image-segmentation', 'subtask': 'semantic-segmentation'} -> 'image-segmentation/semantic-segmentation'"""
    return f"{record['id']}/{record['subtask']}" if record.get("subtask") else record["id"]


def spec(task: Task, which: str) -> dict[str, Any] | None:
    """Hugging Face's JSON Schema for the task's inference 'input' or 'output', if it has one."""
    if not task.spec or which not in task.spec:
        return None
    node = _DATA
    for part in task.spec[which].split("/"):
        node = node / part
    return json.loads(node.read_text(encoding="utf-8"))
