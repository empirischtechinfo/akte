"""Azure Blob Storage: the real Azure SDK against a small local server (azure_blob_server.py)."""

import json
import os
import stat
import sys
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs

import pytest
from typer.testing import CliRunner

pytest.importorskip("azure.storage.blob")

from azure.storage.blob import ContainerSasPermissions, generate_container_sas  # noqa: E402
from azure_blob_server import ACCOUNT, ACCOUNT_KEY, BlobServer  # noqa: E402
from conftest import GENERIC_BUILD, GENERIC_DEFINITION  # noqa: E402

from akte import azure_store, credentials  # noqa: E402
from akte.cli import app  # noqa: E402
from akte.errors import VaultError  # noqa: E402
from akte.settings import Settings, global_config_path, load_settings, read_settings_file, write_settings  # noqa: E402
from akte.store import open_store  # noqa: E402
from akte.vault import Vault  # noqa: E402


@pytest.fixture
def server():
    with BlobServer() as running:
        running.containers["runs"] = {}
        yield running


@pytest.fixture
def cli():
    runner = CliRunner()

    def invoke(*args, ok=True, input=None):
        result = runner.invoke(app, [str(a) for a in args], input=input)
        if ok:
            assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        return result

    return invoke


@pytest.fixture
def emulator(server):
    """This machine sends Azure requests to the local server (as --endpoint-url does for Azurite)."""
    write_settings(global_config_path(), {"storage": "azure", "endpoint_url": server.url})
    return server


@pytest.fixture
def azure(server):
    """This machine set up for the container 'runs', without a key yet."""
    write_settings(
        global_config_path(),
        {"storage": "azure", "azure_account": ACCOUNT, "endpoint_url": server.url, "bucket": "runs"},
    )
    return server


def test_init_global_with_flags_asks_nothing_without_a_terminal(cli, server, monkeypatch):
    flags = ["--storage", "azure", "--azure-account", ACCOUNT, "--endpoint-url", server.url, "--bucket", "runs"]
    result = cli("init", "--global", *flags, ok=False)
    assert "no Azure key found. Run `akte init --global`" in result.output
    assert load_settings().bucket == "runs"  # the settings are saved before the test
    monkeypatch.setenv("AZURE_STORAGE_KEY", ACCOUNT_KEY)
    result = cli("init", "--global", *flags)
    assert f"ok: Azure container runs in account {ACCOUNT} is reachable" in result.output


@pytest.fixture
def small_blocks(monkeypatch):
    """1 MB blocks and chunks, so that a 3 MB file goes up and down in pieces."""
    for name in azure_store.TRANSFER:
        monkeypatch.setitem(azure_store.TRANSFER, name, 1024**2)


def sas_token(server, good=True, rights="rwdl"):
    token = generate_container_sas(
        ACCOUNT, "runs", account_key=ACCOUNT_KEY,
        permission=ContainerSasPermissions.from_string(rights),
        expiry=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    server.sas_signatures.add(parse_qs(token)["sig"][0])
    return token if good else "&".join("sig=AAAA" if p.startswith("sig=") else p for p in token.split("&"))


def test_runs_and_datasets_on_azure(cli, azure, workdir, tmp_path, monkeypatch, small_blocks):
    monkeypatch.setenv("AZURE_STORAGE_KEY", ACCOUNT_KEY)
    cli("init", "--project", "demo", "--task", "text-classification", "--profile", "generic")
    (workdir / "akte.yaml").write_text(GENERIC_DEFINITION)
    (workdir / "build.yaml").write_text(GENERIC_BUILD)
    (workdir / "out").mkdir()
    model = os.urandom(3 * 1024**2 + 17)  # bigger than one block
    (workdir / "out" / "model.bin").write_bytes(model)
    (workdir / "out" / "empty.txt").write_bytes(b"")
    (workdir / "data").mkdir()
    (workdir / "data" / "train.csv").write_text("text,label\nhello,1\n")

    run_id = cli("push", "-M", "out", "--data", "data", "--build", "build.yaml", "--metric", "test.acc=0.9",
                 "-m", "first", "--alias", "production", "-q").stdout.strip()
    blobs = azure.containers["runs"]
    assert f"akte/projects/demo/runs/{run_id}/manifest.json" in blobs
    assert blobs[f"akte/projects/demo/runs/{run_id}/model/out/model.bin"].data == model
    cli("push", "-M", "out", "--build", "build.yaml", "--metric", "test.acc=0.8", "-q")

    listing = cli("ls").output
    assert run_id in listing and "production" in listing
    assert json.loads(cli("show", "production", "--json").stdout)["run_id"] == run_id
    restored = tmp_path / "restored"
    cli("pull", "production", "--with-data", "-o", restored)
    assert (restored / "model" / "out" / "model.bin").read_bytes() == model
    assert (restored / "model" / "out" / "empty.txt").read_bytes() == b""
    assert (restored / "data" / "train.csv").is_file()

    assert "pushed cylinder@v1" in cli("datasets", "push", "data", "-n", "cylinder").output
    cli("datasets", "pull", "cylinder@v1", "-o", tmp_path / "ds")
    assert (tmp_path / "ds" / "data" / "train.csv").read_text() == "text,label\nhello,1\n"
    assert "cylinder@v1" in cli("datasets").output
    # The cache is per storage account, as container names repeat across accounts.
    assert (tmp_path / "cache" / "akte" / "azure" / ACCOUNT / "runs" / "akte" / "demo" / f"{run_id}.json").is_file()


def test_store_methods_and_block_transfers(azure, tmp_path, monkeypatch, small_blocks):
    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING", azure.connection_string())
    store = open_store(load_settings())
    assert store.cache_id == f"azure/{ACCOUNT}/runs"
    store.check()
    assert store.read("a/x.json") is None and not store.exists("a/x.json")
    store.write("a/x.json", b"{}", "application/json")
    assert store.read("a/x.json") == b"{}" and store.exists("a/x.json")
    assert store.create("a/once.json", b"1") and not store.create("a/once.json", b"2")
    assert store.read("a/once.json") == b"1"
    assert azure.containers["runs"]["a/once.json"].content_type == "application/json"

    data = os.urandom(3 * 1024**2 + 5)
    (tmp_path / "big").write_bytes(data)
    moved = []
    store.upload(tmp_path / "big", "b/c/big", moved.append)
    assert sum(moved) == len(data) and len(moved) > 1
    assert any("comp=blocklist" in r for r in azure.requests)
    moved.clear()
    store.download("b/c/big", tmp_path / "out" / "big", moved.append)
    assert (tmp_path / "out" / "big").read_bytes() == data and sum(moved) == len(data)
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["big"]  # no temporary file left

    assert store.list_dirs("") == ["a", "b"] and store.list_dirs("b/") == ["c"]
    assert store.list_keys("a/") == ["a/once.json", "a/x.json"]
    store.delete("a/x.json")
    store.delete("a/x.json")  # deleting a missing blob is fine, as in S3
    assert not store.exists("a/x.json")
    with pytest.raises(VaultError, match="not found in Azure container runs"):
        store.download("missing", tmp_path / "missing")
    assert not list(tmp_path.glob(".missing*"))


def test_init_global_asks_for_the_account_the_container_and_a_key(cli, terminal, emulator):
    result = cli("init", "--global", input=f"\n{ACCOUNT}\nruns\n{ACCOUNT_KEY}\n")
    assert "Keep the runs in s3 or azure [azure]" in result.output
    assert f"ok: Azure container runs in account {ACCOUNT} is reachable" in result.output
    assert ACCOUNT_KEY not in result.output  # the prompt hides the key
    assert read_settings_file(global_config_path()) == {
        "storage": "azure", "endpoint_url": emulator.url, "azure_account": ACCOUNT, "bucket": "runs"
    }
    path = credentials.credentials_path()
    assert credentials.load()["azure"] == {"account": ACCOUNT, "account_key": ACCOUNT_KEY}
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "no runs in project" in cli("ls", "--project", "demo").output  # the saved key works


def test_a_command_asks_for_the_azure_key_that_it_misses(cli, terminal, azure):
    result = cli("ls", "--project", "demo", input=f"{sas_token(azure)}\n")
    assert "Azure account key or SAS token: " in result.output and "no runs in project" in result.output
    assert set(credentials.load()["azure"]) == {"account", "sas_token"}
    result = cli("init", "--global", input=f"\n\n\n{azure.connection_string()}\n")
    assert "Azure account key or SAS token (press Enter to use the saved key)" in result.output
    assert credentials.load()["azure"] == {"account": ACCOUNT, "connection_string": azure.connection_string()}


def test_the_environment_wins_over_a_saved_azure_key(cli, terminal, azure, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_KEY", ACCOUNT_KEY)
    result = cli("init", "--global", input="\n\n\n")
    assert "using the key in AZURE_STORAGE_KEY" in result.output and "SAS token" not in result.output
    assert "is reachable" in result.output and not credentials.credentials_path().exists()


def test_logout_deletes_the_saved_azure_key(cli, terminal, azure, monkeypatch):
    cli("ls", "--project", "demo", input=f"{sas_token(azure)}\n")  # saves the SAS token
    result = cli("logout")
    assert f"deleted the saved Azure key for storage account {ACCOUNT}" in result.output
    assert "note:" not in result.output  # the fixture's AWS key is not for this machine's storage
    assert not credentials.credentials_path().exists()
    monkeypatch.setenv("AZURE_STORAGE_KEY", ACCOUNT_KEY)
    result = cli("logout")
    assert "no saved key to delete" in result.output
    assert "note: akte can still use the key in AZURE_STORAGE_KEY" in result.output


def test_a_refused_key_is_not_saved(cli, terminal, azure):
    result = cli("ls", "--project", "demo", input=f"{sas_token(azure, good=False)}\n", ok=False)
    assert result.exit_code == 1
    assert "Azure refused the key you entered (AuthenticationFailed): run `akte init --global`" in result.output
    assert not credentials.credentials_path().exists()


def test_without_a_terminal_akte_names_the_ways_to_give_a_key(cli, azure):
    message = "no Azure key found. Run `akte init --global` to enter an account key or SAS token"
    assert message in cli("ls", "--project", "demo", ok=False).output
    credentials.save("azure", {"account": "other", "account_key": ACCOUNT_KEY})  # for another account
    assert message in cli("ls", "--project", "demo", ok=False).output


def test_a_new_kind_of_storage_drops_the_old_endpoint(cli, terminal, azure):
    # The fixture has the AWS key in AWS_ACCESS_KEY_ID, so akte asks for no S3 key.
    result = cli("init", "--global", "--no-check", input="s3\nmy-bucket\n")
    assert "using the key in AWS_ACCESS_KEY_ID" in result.output
    assert read_settings_file(global_config_path()) == {"storage": "s3", "azure_account": ACCOUNT, "bucket": "my-bucket"}


def test_a_sas_token_without_write_rights_is_one_clear_line(cli, azure, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", sas_token(azure, rights="rl"))
    store = open_store(load_settings())
    store.check()  # reading and listing work
    assert store.read("akte/x.json") is None and store.list_keys("akte/") == []
    with pytest.raises(VaultError) as refused:
        store.write("akte/x.json", b"{}")
    assert str(refused.value) == (
        "Azure denied access to container 'runs' (AuthorizationPermissionMismatch): a SAS token needs "
        "read, write, delete and list rights"
    )
    assert azure.containers["runs"] == {}


def test_a_missing_container_is_one_clear_line(cli, azure, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_KEY", ACCOUNT_KEY)
    monkeypatch.setenv("AKTE_BUCKET", "nope")
    result = cli("ls", "--project", "demo", ok=False)
    assert result.exit_code == 1
    assert "no container 'nope' in Azure storage account 'devstoreaccount1'" in result.output
    assert "Traceback" not in result.output


def test_which_azure_secret_wins(monkeypatch):
    settings = Settings(bucket="runs", storage="azure", azure_account=ACCOUNT)
    assert credentials.azure_secret(settings) is None
    credentials.save("azure", {"account": ACCOUNT, "sas_token": "sv=1&sig=x"})
    assert credentials.azure_secret(settings).source == "the saved key"
    # Without an endpoint, the store uses the account's own URL. No request goes out here.
    assert open_store(settings).container.url == f"https://{ACCOUNT}.blob.core.windows.net/runs"
    for variable, kind in [("AZURE_STORAGE_SAS_TOKEN", "sas_token"), ("AZURE_STORAGE_KEY", "account_key"),
                           ("AZURE_STORAGE_CONNECTION_STRING", "connection_string")]:
        monkeypatch.setenv(variable, "x")  # each one wins over the ones before
        assert credentials.azure_secret(settings).kind == kind
    assert credentials.azure_kind(ACCOUNT_KEY) == "account_key"
    assert credentials.azure_kind("A" * 83 + "sig==") == "account_key"  # base64 can end like that
    assert credentials.azure_kind("?sv=2024-01-01&sp=r&sig=abc%3D") == "sas_token"
    assert credentials.azure_kind("AccountName=a;AccountKey=b") == "connection_string"


def test_a_clear_message_without_the_azure_extra(monkeypatch):
    monkeypatch.delitem(sys.modules, "akte.azure_store", raising=False)
    monkeypatch.setitem(sys.modules, "azure.storage.blob", None)
    with pytest.raises(VaultError, match=r"pip install 'akte\[azure\]'"):
        Vault(Settings(bucket="runs", storage="azure", azure_account=ACCOUNT))
    with pytest.raises(VaultError, match="unknown storage 'gcs'"):
        Vault(Settings(bucket="runs", storage="gcs"))
