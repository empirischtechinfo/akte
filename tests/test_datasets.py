"""Datasets: stored ones (push --data, datasets push) and ones that runs name by source."""

import json

import yaml

from akte import __version__


def keys(s3, bucket, prefix=""):
    return [o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])]


def push(cli, *args):
    """Push quietly with the generic project's build form and required metric; return the run id."""
    result = cli("push", "-q", *args, "--build", "build.yaml", "--metric", "test.acc=0.5")
    return result.stdout.strip().splitlines()[-1]


def name_training_data(project, *sources):
    build = yaml.safe_load((project / "build.yaml").read_text())
    build["data"] = {"train": list(sources)}
    (project / "build.yaml").write_text(yaml.safe_dump(build, sort_keys=False))


def test_datasets_push_names_versions_and_skips_unchanged_data(cli, project, s3, bucket, tmp_path):
    first = cli("datasets", "push", "data", "-n", "reviews", "-m", "first cut").stdout
    assert "pushing dataset reviews@v1: 2 files" in first and "akte:reviews@v1" in first
    assert "unchanged: reviews@v1" in cli("datasets", "push", "data", "-n", "reviews").stdout
    assert len(keys(s3, bucket, "akte/blobs/")) == 2

    (project / "data" / "train.csv").write_text("text,label\nhello,1\nmore,0\n")
    assert "would push 2 files" in cli("datasets", "push", "data", "-n", "reviews", "--dry-run").stdout
    assert cli("datasets", "push", "data", "-n", "reviews", "-q").stdout.strip() == "reviews@v2"
    assert len(keys(s3, bucket, "akte/blobs/")) == 3  # only the changed file was uploaded
    assert len(keys(s3, bucket, "akte/datasets/names/reviews/")) == 2

    taken = cli("datasets", "push", "data/test.csv", "-n", "reviews", "--version", "v1", ok=False)
    assert "reviews@v1 already exists with other files" in taken.output
    assert "unchanged" in cli("datasets", "push", "data", "-n", "reviews", "--version", "v2").stdout
    assert "invalid dataset name" in cli("datasets", "push", "data", "-n", "my reviews", ok=False).output

    listed = {d["label"]: d for d in json.loads(cli("datasets", "--json").stdout)}
    assert set(listed) == {"reviews@v1", "reviews@v2"}
    assert listed["reviews@v1"]["versions"][0]["message"] == "first cut" and listed["reviews@v1"]["runs"] == 0
    assert (tmp_path / "cache/akte/test-bucket/akte/.datasets/names/reviews/v1.json").is_file()


def test_datasets_lists_stored_and_referenced_data_with_the_runs_that_used_them(cli, project):
    cli("datasets", "push", "data", "-n", "reviews", "-q")
    name_training_data(project, {"source": "akte:reviews@v1", "split": "train"}, {"source": "hf:org/extra", "revision": "abc123"})
    trained = push(cli, "-M", "out")
    uploaded = push(cli, "-M", "out", "-d", "data")  # the same files as reviews@v1, so the same dataset

    found = {d["label"]: d for d in json.loads(cli("datasets", "--json").stdout)}
    assert set(found) == {"reviews@v1", "hf:org/extra", "s3://test-bucket/eval"}
    reviews = found["reviews@v1"]
    assert (reviews["kind"], reviews["files"], reviews["runs"]) == ("stored", 2, 2)
    assert sorted((u["run_id"], u["role"], u["split"]) for u in reviews["uses"]) == sorted(
        [(trained, "data.train", "train"), (uploaded, "data.train", "train"), (uploaded, "data", None)]
    )
    extra = found["hf:org/extra"]
    assert (extra["kind"], extra["revision"], extra["runs"]) == ("reference", "abc123", 2)
    evaluation = found["s3://test-bucket/eval"]  # from the eval set in akte.yaml
    assert evaluation["revision"] == "v1" and {u["role"] for u in evaluation["uses"]} == {"eval_sets.test"}
    assert {d["label"] for d in json.loads(cli("datasets", "-p", "demo", "--json").stdout)} == set(found)
    assert json.loads(cli("datasets", "-p", "other", "--json").stdout) == []

    table = cli("datasets").stdout
    assert "reviews@v1" in table and "hf:org/extra" in table and "abc123" in table
    shown = json.loads(cli("datasets", "show", "reviews", "--json").stdout)
    assert [d["label"] for d in shown] == ["reviews@v1"] and len(shown[0]["file_list"]) == 2
    by_fingerprint = json.loads(cli("datasets", "show", reviews["fingerprint"][:8], "--json").stdout)
    assert by_fingerprint[0]["label"] == "reviews@v1"
    by_source = cli("datasets", "show", "hf:org/extra").stdout
    assert "named by source" in by_source and trained in by_source and uploaded in by_source
    assert "no stored dataset 'nothing'" in cli("datasets", "show", "nothing", ok=False).output
    assert "has no version 'v7' (it has v1)" in cli("datasets", "show", "reviews@v7", ok=False).output


def test_datasets_pull_restores_and_verifies(cli, project, tmp_path, s3, bucket):
    cli("datasets", "push", "data", "-n", "reviews", "-q")
    cli("datasets", "pull", "reviews@v1", "-o", tmp_path / "restored")
    assert (tmp_path / "restored/data/train.csv").read_text() == (project / "data/train.csv").read_text()
    cli("datasets", "pull", "akte:reviews@v1")  # default folder: named after the dataset
    assert (project / "reviews-v1/data/test.csv").read_text() == (project / "data/test.csv").read_text()

    for key in keys(s3, bucket, "akte/blobs/"):
        s3.put_object(Bucket=bucket, Key=key, Body=b"garbage")
    tampered = cli("datasets", "pull", "reviews", "-o", tmp_path / "bad", ok=False)
    assert tampered.exit_code == 1 and "checksum mismatch" in tampered.output


def test_push_refuses_akte_references_that_name_no_stored_dataset(cli, project):
    name_training_data(project, {"source": "akte:reviews@v9"}, {"source": "akte:reviews"})
    result = cli("push", "-M", "out", "--build", "build.yaml", "--metric", "test.acc=0.5", ok=False)
    assert "no dataset reviews@v9 in the bucket" in result.output
    assert "'akte:reviews' needs a version" in result.output


def test_python_api_for_datasets(project, s3, monkeypatch):
    from akte import Vault

    vault = Vault.from_settings()
    version = vault.push_dataset(project / "data", name="reviews", message="from python")
    assert version.ref == "reviews@v1" and vault.resolve_dataset("reviews") == version.fingerprint
    assert [d.label for d in vault.datasets()] == ["reviews@v1"]
    assert sorted(f.path for f in vault.dataset_files(version.fingerprint)) == ["data/test.csv", "data/train.csv"]

    listed = []
    list_keys = vault.store.list_keys
    monkeypatch.setattr(vault.store, "list_keys", lambda prefix: listed.append(prefix) or list_keys(prefix))
    assert vault.resolve_dataset(version.fingerprint) == version.fingerprint
    assert vault.resolve_dataset(f"akte:{version.fingerprint}") == version.fingerprint
    assert listed == []  # a whole fingerprint needs no listing
    assert vault.resolve_dataset(version.fingerprint[:10]) == version.fingerprint
    assert listed  # a start of one does


def test_version_and_hints_for_files_from_the_old_name(cli, workdir, monkeypatch):
    assert cli("--version").stdout.strip() == f"akte {__version__}"
    (workdir / ".mlvault.toml").write_text('bucket = "test-bucket"\nproject = "demo"\n')
    (workdir / "mlvault.yaml").write_text("version: 1\n")
    monkeypatch.setenv("MLVAULT_BUCKET", "test-bucket")
    result = cli("ls", ok=False)
    assert "no bucket configured" in result.output
    assert ".mlvault.toml to .akte.toml" in result.output and "mlvault.yaml to akte.yaml" in result.output
    assert "rename these variables to AKTE_*: MLVAULT_BUCKET" in result.output
