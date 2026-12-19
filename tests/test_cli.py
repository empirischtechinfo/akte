"""End-to-end tests against an in-memory S3 (moto): no AWS account needed."""

import json
import subprocess


def with_defaults(args):
    """Every push needs a build form and the project's required metric (test.acc)."""
    args = [str(a) for a in args]
    if "--build" not in args:
        args += ["--build", "build.yaml"]
    if "--metric" not in args and "--metrics" not in args:
        args += ["--metric", "test.acc=0.5"]
    return args


def push(cli, *args):
    """Push quietly and return the new run id."""
    return cli("push", "-q", *with_defaults(args)).stdout.strip().splitlines()[-1]


def push_result(cli, *args, ok=True):
    return cli("push", *with_defaults(args), ok=ok)


def manifest_of(cli, ref="latest"):
    return json.loads(cli("show", ref, "--json").stdout)


def keys(s3, bucket, prefix=""):
    return [o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])]


def test_init_writes_project_file(cli, workdir, bucket):
    result = cli("init", "--bucket", bucket, "--project", "demo", "--task", "image-segmentation/semantic-segmentation")
    text = (workdir / ".akte.toml").read_text()
    assert f'bucket = "{bucket}"' in text and 'project = "demo"' in text
    assert 'task = "image-segmentation/semantic-segmentation"' in text and 'profile = "image-segmentation"' in text
    assert "reachable" in result.stdout and "Image Segmentation / Semantic Segmentation" in result.stdout
    assert "labels:" in (workdir / "akte.yaml").read_text()  # the empty form to fill in


def test_global_bucket_and_default_project_name(cli, workdir, bucket):
    cli("init", "--global", "--bucket", bucket)
    cli("init", "--task", "image-classification")  # project name defaults to the folder name
    assert 'project = "work"' in (workdir / ".akte.toml").read_text()


def test_push_records_everything(cli, project, s3, bucket):
    run_id = push(
        cli, "-M", "out", "-c", "train.yaml", "--metrics", "metrics.json", "--metric", "test.acc=0.88",
        "-d", "data", "-t", "model=distilbert", "-m", "first try",
    )
    m = manifest_of(cli, run_id)
    assert (m["run_id"], m["project"], m["message"]) == (run_id, "demo", "first try")
    assert m["metrics"] == {"test.acc": 0.88, "test.loss": 0.23}
    assert m["params"] == {"lr": 0.001, "epochs": 3, "model.name": "distilbert", "model.layers": [64, 32]}
    assert m["tags"] == {"model": "distilbert"}
    assert {f["path"] for f in m["files"]} == {
        "model/out/model.bin", "model/out/tokenizer.json", "config/train.yaml", "metrics/metrics.json",
        "project/akte.yaml", "build/build.yaml",
    }
    assert m["profile"] == "generic@1" and m["definition"]["version"] == 1 and m["build"]["seed"] == 0
    assert sorted(d["path"] for d in m["data"]) == ["data/test.csv", "data/train.csv"]
    stored = keys(s3, bucket, "akte/")
    assert f"akte/projects/demo/runs/{run_id}/manifest.json" in stored
    assert sum(k.startswith("akte/blobs/") for k in stored) == 2
    assert "demo" in cli("projects").stdout


def test_unchanged_data_is_not_uploaded_twice(cli, project, s3, bucket):
    push(cli, "-M", "out", "-d", "data")
    second = push_result(cli, "-M", "out", "-d", "data")
    assert "0 new" in second.stdout
    assert len(keys(s3, bucket, "akte/blobs/")) == 2

    (project / "data" / "train.csv").write_text("text,label\nhello,1\nmore,0\n")
    third = push_result(cli, "-M", "out", "-d", "data")
    assert "1 new" in third.stdout
    assert len(keys(s3, bucket, "akte/blobs/")) == 3
    fingerprints = [r["data_fingerprint"] for r in json.loads(cli("ls", "--json").stdout)]
    assert len(fingerprints) == 3 and len(set(fingerprints)) == 2


def test_ls_ranks_by_metric_and_latest_is_newest(cli, project):
    ids = [push(cli, "-M", "out", "--metric", f"test.acc={acc}") for acc in (0.7, 0.9, 0.8)]
    ranked = [r["run_id"] for r in json.loads(cli("ls", "--sort", "test.acc", "--json").stdout)]
    assert ranked == [ids[1], ids[2], ids[0]]
    lowest_first = [r["run_id"] for r in json.loads(cli("ls", "--sort", "test.acc", "--asc", "--json").stdout)]
    assert lowest_first == [ids[0], ids[2], ids[1]]
    assert manifest_of(cli, "latest")["run_id"] == ids[2]
    table = cli("ls").stdout
    assert all(run_id in table for run_id in ids) and "acc" in table


def test_ls_filters_on_tags(cli, project):
    keep = push(cli, "-M", "out", "-t", "task=clf")
    push(cli, "-M", "out", "-t", "task=ner")
    assert [r["run_id"] for r in json.loads(cli("ls", "-w", "task=clf", "--json").stdout)] == [keep]


def test_refs_resolve_by_suffix_prefix_and_alias(cli, project):
    run_id = push(cli, "-M", "out")
    assert manifest_of(cli, run_id[-6:])["run_id"] == run_id

    cli("alias", "set", "production", run_id)
    assert manifest_of(cli, "production")["run_id"] == run_id
    assert run_id in cli("alias", "ls").stdout
    assert "production" in cli("ls").stdout

    push(cli, "-M", "out")
    ambiguous = cli("show", run_id[:8], ok=False)  # the date prefix matches both runs
    assert ambiguous.exit_code == 1 and "matches 2 runs" in ambiguous.output

    cli("alias", "rm", "production")
    assert cli("show", "production", ok=False).exit_code == 1


def test_alias_on_push_and_name_validation(cli, project):
    run_id = push(cli, "-M", "out", "-a", "candidate")
    assert manifest_of(cli, "candidate")["run_id"] == run_id
    for bad in ("latest", "1abc", "a/b"):
        result = cli("alias", "set", bad, run_id, ok=False)
        assert result.exit_code == 1 and "invalid alias" in result.output


def test_pull_restores_and_verifies(cli, project, tmp_path, s3, bucket):
    run_id = push(cli, "-M", "out", "-c", "train.yaml", "-d", "data")

    full = tmp_path / "restored"
    cli("pull", run_id, "-o", full, "--with-data")
    assert (full / "model/out/model.bin").read_bytes() == (project / "out/model.bin").read_bytes()
    assert (full / "data/train.csv").read_text() == (project / "data/train.csv").read_text()
    assert json.loads((full / "manifest.json").read_text())["run_id"] == run_id

    only_model = tmp_path / "only-model"
    cli("pull", run_id, "-o", only_model, "--only", "model")
    assert (only_model / "model/out/model.bin").exists() and not (only_model / "config").exists()

    # Tamper with the stored model: pull must refuse it.
    key = f"akte/projects/demo/runs/{run_id}/model/out/model.bin"
    s3.put_object(Bucket=bucket, Key=key, Body=b"garbage")
    result = cli("pull", run_id, "-o", tmp_path / "bad", ok=False)
    assert result.exit_code == 1 and "checksum mismatch" in result.output


def test_compare_shows_metric_changes_and_differing_params(cli, project):
    a = push(cli, "-c", "train.yaml", "--metric", "test.acc=0.80")
    (project / "train.yaml").write_text("lr: 0.01\nepochs: 3\nmodel:\n  name: distilbert\n  layers: [64, 32]\n")
    b = push(cli, "-c", "train.yaml", "--metric", "test.acc=0.85")
    table = cli("compare", a, b).stdout
    assert a in table and b in table and "+0.05" in table and "lr" in table and "epochs" not in table
    assert "epochs" in cli("compare", a, b, "--all").stdout


def test_dry_run_uploads_nothing(cli, project, s3, bucket):
    result = push_result(cli, "-M", "out", "-d", "data", "--dry-run")
    assert "nothing was uploaded" in result.stdout
    assert keys(s3, bucket) == []


def test_interrupted_push_stays_invisible(cli, project, s3, bucket):
    run_id = "20260101-000000-abcdef"
    s3.put_object(Bucket=bucket, Key=f"akte/projects/demo/runs/{run_id}/model/x.bin", Body=b"partial")
    assert "no runs" in cli("ls").stdout
    result = cli("show", run_id, ok=False)
    assert result.exit_code == 1 and "incomplete" in result.output


def test_git_state_and_lockfiles_are_captured(cli, project):
    def git(*args):
        subprocess.run(["git", *args], cwd=project, check=True, capture_output=True)

    git("init", "-q")
    git("remote", "add", "origin", "https://someone:s3cret@github.com/acme/models.git")
    git("add", "train.yaml")
    git("-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "commit.gpgsign=false", "commit", "-qm", "init")
    (project / "train.yaml").write_text("lr: 0.5\n")
    (project / "requirements.txt").write_text("torch==2.5.0\n")

    result = push_result(cli, "-c", "train.yaml")
    assert "uncommitted changes" in result.output
    m = manifest_of(cli)
    assert m["git"]["dirty"] is True and len(m["git"]["commit"]) == 40
    assert m["git"]["remote"] == "https://github.com/acme/models.git"  # credentials stripped
    assert {"git/diff.patch", "env/requirements.txt"} <= {f["path"] for f in m["files"]}


def test_secret_looking_config_values_trigger_a_warning(cli, project):
    (project / "train.yaml").write_text(
        "lr: 0.1\nwandb:\n  api_key: abcdef0123456789abcdef\ntokenizer:\n  pad_token: '<pad>'\n"
    )
    result = push_result(cli, "-c", "train.yaml")
    assert "wandb.api_key" in result.output and "pad_token" not in result.output


def test_errors_are_one_line_not_tracebacks(cli, workdir, bucket):
    result = cli("push", "--metric", "acc=1", ok=False)
    assert result.exit_code == 1 and "no bucket configured" in result.output
    cli("init", "--bucket", bucket, "--project", "demo", "--task", "text-classification")
    assert "must be a number" in cli("push", "--metric", "acc=high", ok=False).output
    assert "nothing to push" in cli("push", ok=False).output
    assert "unknown kind" in cli("pull", "--only", "weights", ok=False).output


def test_manifests_are_cached_locally(cli, project, tmp_path):
    run_id = push(cli, "-M", "out")
    cli("ls")
    assert (tmp_path / "cache" / "akte" / "test-bucket" / "akte" / "demo" / f"{run_id}.json").is_file()


def test_python_api(project, s3):
    from akte import Vault

    vault = Vault.from_settings()
    run = vault.push(
        models="out", metrics={"test.acc": 0.9}, build=project / "build.yaml", message="from python", aliases=["candidate"]
    )
    assert vault.get("candidate").run_id == run.run_id
    assert [r.run_id for r in vault.runs()] == [run.run_id]
