"""The task catalog (Hugging Face's task list) and how projects pick a task."""

import json

import pytest

from akte import tasks
from akte.errors import VaultError
from akte.manifest import Manifest
from akte.settings import PROJECT_FILE


def test_bundled_catalog_is_complete():
    all_tasks = tasks.all_tasks()
    ids = [t.id for t in all_tasks]
    assert len(ids) > 40 and len(ids) == len(set(ids))
    assert {"image-classification", "object-detection", "image-segmentation", "text-classification"} <= set(ids)
    assert tasks.source().startswith("@huggingface/tasks@")
    labels = tasks.modalities()
    for task in all_tasks:
        assert task.modality in labels, task.id
        assert len(task.subtasks) == len(set(task.subtasks)), task.id
        for which in ("input", "output"):
            if task.spec and which in task.spec:
                assert isinstance(tasks.spec(task, which), dict), (task.id, which)

    segmentation = tasks.get("image-segmentation")
    assert segmentation.modality == "cv"
    assert {"semantic-segmentation", "instance-segmentation", "panoptic-segmentation"} <= set(segmentation.subtasks)
    assert any("Intersection over Union" in m["name"] for m in segmentation.metrics)


def test_resolving_task_references():
    task, subtask = tasks.resolve("image-segmentation/semantic-segmentation")
    assert (task.id, subtask) == ("image-segmentation", "semantic-segmentation")
    assert tasks.ref(tasks.describe("object-detection")) == "object-detection"
    with pytest.raises(VaultError, match="did you mean image-segmentation"):
        tasks.resolve("image-segmentaton")
    with pytest.raises(VaultError, match="has no subtask"):
        tasks.resolve("image-segmentation/salient")


def test_tasks_command_lists_filters_and_shows(cli):
    listing = cli("tasks").stdout
    assert "Computer Vision" in listing and "image-segmentation" in listing and "semantic-segmentation" in listing

    cv = json.loads(cli("tasks", "--modality", "cv", "--json").stdout)
    assert cv and all(t["modality"] == "cv" for t in cv)
    assert "object-detection" in {t["id"] for t in cv}
    assert [t["id"] for t in json.loads(cli("tasks", "-s", "panoptic", "--json").stdout)] == ["image-segmentation"]

    detail = cli("tasks", "show", "image-segmentation").stdout
    assert "Mean Intersection over Union" in detail and "parameters.mask_threshold" in detail
    assert "akte init --task image-segmentation  (or image-segmentation/SUBTASK)" in detail
    assert "unknown modality" in cli("tasks", "--modality", "vision", ok=False).output


def test_init_requires_a_task_from_the_catalog(cli, workdir, bucket):
    assert "choose this project's task" in cli("init", "--bucket", bucket, ok=False).output
    assert "unknown task" in cli("init", "--bucket", bucket, "--task", "segmentation", ok=False).output
    assert "has no subtask" in cli("init", "--bucket", bucket, "--task", "object-detection/x", ok=False).output
    assert "per folder" in cli("init", "--global", "--task", "object-detection", ok=False).output
    assert not (workdir / PROJECT_FILE).exists()


def test_every_build_records_the_task_and_the_first_push_registers_it(cli, project, s3, bucket):
    run_id = cli("push", "-q", "--metric", "test.acc=0.9", "--build", "build.yaml").stdout.strip().splitlines()[-1]
    manifest = json.loads(cli("show", run_id, "--json").stdout)
    assert manifest["schema_version"] == 3
    assert manifest["task"] == {"id": "text-classification", "subtask": None, "catalog": tasks.source()}

    registration = json.loads(s3.get_object(Bucket=bucket, Key="akte/projects/demo/project.json")["Body"].read())
    assert registration["task"]["id"] == "text-classification"
    assert "text-classification" in cli("projects").stdout
    assert "task" in cli("show", run_id).stdout


def test_a_projects_task_cannot_change(cli, project):
    cli("push", "--metric", "test.acc=0.9", "--build", "build.yaml")
    refused = cli("init", "--task", "image-classification", ok=False)
    assert "already registered as task 'text-classification'" in refused.output

    # Editing the local file anyway doesn't get past push.
    cli("init", "--task", "image-classification", "--no-check")
    blocked = cli("push", "--metric", "test.acc=0.9", "--build", "build.yaml", ok=False)
    assert "registered as task 'text-classification'" in blocked.output


def test_racing_first_pushes_must_agree_with_the_registration(project):
    """Pushes planned before the project was registered, executed after another push registered it."""
    from akte import Vault

    vault = Vault.from_settings()
    definition = project / "akte.yaml"

    def plan():
        return vault.plan_push(metrics={"test.acc": 0.5}, build=project / "build.yaml")

    first, same = plan(), plan()
    definition.write_text(definition.read_text().replace("revision: v1", "revision: v2"))
    changed = plan()  # a different akte.yaml, still version 1
    definition.write_text(definition.read_text().replace("version: 1", "version: 2"))
    bumped = plan()

    vault.execute_push(first)
    vault.execute_push(same)  # the same definition: fine
    with pytest.raises(VaultError, match="differs from version 1"):
        vault.execute_push(changed)
    with pytest.raises(VaultError, match="push again"):
        vault.execute_push(bumped)
    assert {r.run_id for r in vault.runs()} == {first.manifest.run_id, same.manifest.run_id}

    vault.execute_push(plan())  # planned again, version 2 now updates the registration
    assert vault.registration()["definition"]["version"] == 2


def test_a_new_machine_picks_up_the_registered_task(cli, project, tmp_path, monkeypatch, bucket):
    cli("push", "--metric", "test.acc=0.9", "--build", "build.yaml")
    elsewhere = tmp_path / "other-laptop"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    cli("init", "--bucket", bucket, "--project", "demo")  # no --task: the bucket already knows it
    settings = (elsewhere / PROJECT_FILE).read_text()
    assert 'task = "text-classification"' in settings and 'profile = "generic"' in settings
    assert "primary_metric: test.acc" in (elsewhere / "akte.yaml").read_text()  # pulled from the bucket


def test_rerunning_init_keeps_the_project_name(cli, project):
    cli("init", "--prefix", "akte")  # e.g. to change a setting; folder is "work", project is "demo"
    assert 'project = "demo"' in (project / PROJECT_FILE).read_text()


def test_version_1_manifests_still_load():
    old = {"run_id": "20260101-000000-abcdef", "project": "demo", "created_at": "2026-01-01T00:00:00+00:00",
           "schema_version": 1, "files": [], "data": []}
    manifest = Manifest.from_json(json.dumps(old))
    assert manifest.task == {} and manifest.schema_version == 1
