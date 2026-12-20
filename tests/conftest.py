import os

import boto3
import pytest
from moto import mock_aws
from typer.testing import CliRunner

from akte.cli import app


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    """Fake AWS credentials, private config/cache folders, and an empty working folder."""
    for name in list(os.environ):
        if name.startswith(("AKTE_", "MLVAULT_", "AWS_", "AZURE_")):  # MLVAULT_*: akte's old name
            monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")  # no instance role lookups
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("COLUMNS", "200")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


@pytest.fixture
def terminal(monkeypatch):
    """Commands run as in a terminal, so akte asks for what it's missing (answers come from input=)."""
    monkeypatch.setattr("akte.cli._interactive", lambda: True)


@pytest.fixture
def bucket():
    return "test-bucket"


@pytest.fixture
def s3(bucket):
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=bucket)
        yield client


@pytest.fixture
def cli(s3):
    runner = CliRunner()

    def invoke(*args, ok=True, input=None):
        result = runner.invoke(app, [str(a) for a in args], input=input)
        if ok:
            assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        return result

    return invoke


# The storage tests use the generic profile, with one required metric (test.acc).
GENERIC_DEFINITION = """\
version: 1
metric_definitions:
  acc: {goal: max, range: [0, 1]}
  loss: {goal: min, range: [0, null]}
eval_sets:
  test: {source: s3://test-bucket/eval, revision: v1, metrics: [acc]}
primary_metric: test.acc
"""
GENERIC_BUILD = """\
base_model: {id: distilbert-base-uncased, revision: null}
seed: 0
framework: {name: transformers, version: 4.46.2}
"""


@pytest.fixture
def project(cli, workdir, bucket):
    """An initialised project folder with typical training outputs."""
    cli("init", "--bucket", bucket, "--project", "demo", "--task", "text-classification", "--profile", "generic")
    (workdir / "akte.yaml").write_text(GENERIC_DEFINITION)
    (workdir / "build.yaml").write_text(GENERIC_BUILD)
    (workdir / "out").mkdir()
    (workdir / "out" / "model.bin").write_bytes(os.urandom(4096))
    (workdir / "out" / "tokenizer.json").write_text("{}")
    (workdir / "train.yaml").write_text("lr: 0.001\nepochs: 3\nmodel:\n  name: distilbert\n  layers: [64, 32]\n")
    (workdir / "metrics.json").write_text('{"test": {"acc": 0.91, "loss": 0.23}, "curve": [0.5, 0.7]}')
    (workdir / "data").mkdir()
    (workdir / "data" / "train.csv").write_text("text,label\nhello,1\n")
    (workdir / "data" / "test.csv").write_text("text,label\nbye,0\n")
    return workdir
