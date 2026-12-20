"""akte asks for what a push needs: where the runs go, and one key. No AWS CLI, no sign-in.
`akte logout` deletes the saved key."""

import stat
import sys

from akte import credentials
from akte.settings import Settings, global_config_path, load_settings, read_settings_file
from akte.store import S3Store
from akte.vault import Vault

KEY = "AKIAEXAMPLE1234\nexample-secret\n"  # the answers: access key ID, secret access key


def without_aws_variables(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def key_in_use():
    return Vault(load_settings()).store.session.get_credentials().access_key


def test_init_global_asks_for_the_bucket_and_the_key(cli, terminal, bucket, monkeypatch):
    without_aws_variables(monkeypatch)
    result = cli("init", "--global", input=f"\n{bucket}\n{KEY}")  # Enter: s3
    assert "Keep the runs in s3 or azure [s3]" in result.output
    assert f"ok: bucket {bucket} is reachable (region us-east-1)" in result.output
    assert "example-secret" not in result.output
    assert read_settings_file(global_config_path()) == {"storage": "s3", "bucket": bucket, "region": "us-east-1"}
    path = credentials.credentials_path()
    assert credentials.load() == {"aws": {"access_key_id": "AKIAEXAMPLE1234", "secret_access_key": "example-secret"}}
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert key_in_use() == "AKIAEXAMPLE1234"
    assert "no runs in project demo" in cli("ls", "--project", "demo").output


def test_a_command_asks_for_everything_on_a_new_machine(cli, terminal, bucket, monkeypatch):
    without_aws_variables(monkeypatch)
    result = cli("ls", "--project", "demo", input=f"\n{bucket}\n{KEY}")
    assert "akte needs to know where to keep the runs" in result.output
    assert "no runs in project demo" in result.output
    assert read_settings_file(global_config_path())["bucket"] == bucket
    assert "AWS access key ID" not in cli("ls", "--project", "demo").output  # asked once


def test_a_command_asks_only_for_the_key_that_it_misses(cli, terminal, bucket, monkeypatch):
    # The bucket comes from the project's .akte.toml (shared in git), the key from each person.
    cli("init", "--project", "demo", "--task", "text-classification", "--profile", "generic", "--bucket", bucket, "--no-check")
    without_aws_variables(monkeypatch)
    result = cli("ls", input=KEY)
    assert "S3 bucket" not in result.output and "AWS access key ID: " in result.output
    assert f"ok: bucket {bucket} is reachable" in result.output and "no runs in project demo" in result.output
    assert credentials.load()["aws"]["access_key_id"] == "AKIAEXAMPLE1234"
    assert not global_config_path().exists()  # the bucket is the project's: nothing else to save


def test_without_a_terminal_akte_does_not_ask(cli, bucket, monkeypatch):
    assert f"ok: bucket {bucket} is reachable" in cli("init", "--global", "--bucket", bucket).output
    without_aws_variables(monkeypatch)
    monkeypatch.setattr(credentials.shutil, "which", lambda name: None)
    result = cli("ls", "--project", "demo", ok=False)
    assert "no AWS key found. Run `akte init --global` to enter an access key, or set AWS_ACCESS_KEY_ID" in result.output
    assert "aws configure" not in result.output
    monkeypatch.setattr(credentials.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert "(`aws configure` works too)" in cli("ls", "--project", "demo", ok=False).output


def test_flags_in_a_terminal_ask_only_for_a_missing_key(cli, terminal, bucket, monkeypatch):
    without_aws_variables(monkeypatch)
    result = cli("init", "--global", "--bucket", bucket, input=KEY)
    assert "Keep the runs" not in result.output and "AWS access key ID: " in result.output
    assert credentials.load()["aws"]["access_key_id"] == "AKIAEXAMPLE1234"
    result = cli("init", "--global", "--prefix", "runs")  # the key is there: nothing to ask
    assert "AWS access key ID" not in result.output and f"ok: bucket {bucket} is reachable" in result.output


def test_enter_keeps_what_is_there_and_an_answer_replaces_it(cli, terminal, bucket, monkeypatch):
    without_aws_variables(monkeypatch)
    cli("init", "--global", input=f"\n{bucket}\n{KEY}")
    result = cli("init", "--global", input="\n\n\n")  # storage, bucket, key: Enter keeps them
    assert f"S3 bucket [{bucket}]" in result.output
    assert "AWS access key ID (press Enter to use the saved key AKIA...1234)" in result.output
    assert credentials.load()["aws"]["access_key_id"] == "AKIAEXAMPLE1234"
    cli("init", "--global", input="\n\nAKIAOTHER5678\nother-secret\n")
    assert key_in_use() == "AKIAOTHER5678"


def test_a_new_bucket_gets_its_own_region(cli, terminal, s3, bucket, monkeypatch):
    without_aws_variables(monkeypatch)
    s3.create_bucket(Bucket="eu-bucket", CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
    cli("init", "--global", input=f"\n{bucket}\n{KEY}")
    result = cli("init", "--global", input="\neu-bucket\n\n")  # Enter keeps the key
    assert "ok: bucket eu-bucket is reachable (region eu-west-1)" in result.output
    assert read_settings_file(global_config_path())["region"] == "eu-west-1"


def test_the_environment_and_aws_profile_win_over_saved_keys(cli, terminal, bucket, monkeypatch):
    credentials.save("aws", {"access_key_id": "AKIAEXAMPLE1234", "secret_access_key": "example-secret"})
    settings = Settings(bucket=bucket)
    assert credentials.aws_keys(settings) is None  # the fixture set AWS_ACCESS_KEY_ID
    result = cli("init", "--global", input=f"\n{bucket}\n")
    assert "using the key in AWS_ACCESS_KEY_ID" in result.output and "AWS access key ID" not in result.output
    without_aws_variables(monkeypatch)
    assert credentials.aws_keys(settings)["access_key_id"] == "AKIAEXAMPLE1234"
    assert credentials.aws_keys(Settings(bucket=bucket, aws_profile="work")) is None
    monkeypatch.setenv("AWS_PROFILE", "work")
    assert credentials.aws_keys(settings) is None
    assert credentials.aws_source(settings) == "the AWS profile in AWS_PROFILE"


def test_enter_can_use_the_aws_cli_files_and_a_saved_key_wins_over_them(cli, terminal, bucket, tmp_path, monkeypatch):
    without_aws_variables(monkeypatch)
    (tmp_path / "no-aws-credentials").write_text("[default]\naws_access_key_id = AKIAFROMFILE\naws_secret_access_key = x\n")
    result = cli("init", "--global", input=f"\n{bucket}\n\n")
    assert "press Enter to use the key in ~/.aws/credentials" in result.output
    assert key_in_use() == "AKIAFROMFILE" and not credentials.credentials_path().exists()
    cli("init", "--global", input=f"\n\n{KEY}")
    assert key_in_use() == "AKIAEXAMPLE1234"


def test_a_key_that_fails_the_test_is_not_saved(cli, terminal, monkeypatch):
    without_aws_variables(monkeypatch)
    result = cli("init", "--global", input=f"\nno-such-bucket\n{KEY}", ok=False)
    assert result.exit_code == 1 and "S3 error (404)" in result.output
    assert not credentials.credentials_path().exists()
    assert read_settings_file(global_config_path())["bucket"] == "no-such-bucket"  # kept for the next try


def test_bad_answers_are_asked_again(cli, terminal, bucket, monkeypatch):
    without_aws_variables(monkeypatch)
    answers = f"gcs\ns3\nMy_Bucket\ns3://{bucket}/\n   \nAKIAEXAMPLE1234\nexample-secret\n"
    result = cli("init", "--global", input=answers)
    assert "answer s3 or azure" in result.output
    assert "an S3 bucket name has 3 to 63 lowercase letters" in result.output
    assert "an answer is needed" in result.output
    assert read_settings_file(global_config_path())["bucket"] == bucket
    assert credentials.load()["aws"]["access_key_id"] == "AKIAEXAMPLE1234"


def test_logout_deletes_the_saved_key_and_the_next_command_asks_again(cli, terminal, bucket, monkeypatch):
    without_aws_variables(monkeypatch)
    cli("init", "--global", input=f"\n{bucket}\n{KEY}")
    result = cli("logout")
    assert "deleted the saved AWS key AKIA...1234" in result.output and "note:" not in result.output
    assert not credentials.credentials_path().exists()
    assert read_settings_file(global_config_path())["bucket"] == bucket  # the bucket stays set
    assert "no saved key to delete" in cli("logout").output
    result = cli("ls", "--project", "demo", input=KEY)
    assert "S3 bucket" not in result.output and "AWS access key ID: " in result.output
    assert "no runs in project demo" in result.output and key_in_use() == "AKIAEXAMPLE1234"


def test_logout_names_the_keys_that_akte_did_not_save(cli, tmp_path, monkeypatch):
    credentials.save("aws", {"access_key_id": "AKIAEXAMPLE1234", "secret_access_key": "example-secret"})
    result = cli("logout")
    assert "deleted the saved AWS key AKIA...1234" in result.output
    assert "note: akte can still use the key in AWS_ACCESS_KEY_ID" in result.output  # set by the fixture
    without_aws_variables(monkeypatch)
    (tmp_path / "no-aws-credentials").write_text("[default]\naws_access_key_id = AKIAFROMFILE\naws_secret_access_key = x\n")
    result = cli("logout")
    assert "no saved key to delete" in result.output
    assert "note: akte can still use the key in ~/.aws/credentials" in result.output


def test_logout_of_one_storage_keeps_the_other_key(cli):
    aws = {"access_key_id": "AKIAEXAMPLE1234", "secret_access_key": "example-secret"}
    credentials.save("aws", aws)
    credentials.save("azure", {"account": "acct", "sas_token": "sv=1&sig=x"})
    result = cli("logout", "azure")
    assert "deleted the saved Azure key for storage account acct" in result.output and "AWS key" not in result.output
    assert credentials.load() == {"aws": aws}
    if sys.platform != "win32":
        assert stat.S_IMODE(credentials.credentials_path().stat().st_mode) == 0o600
    assert "deleted the saved AWS key AKIA...1234" in cli("logout", "S3").output
    assert not credentials.credentials_path().exists()
    assert cli("logout", "gcs", ok=False).exit_code == 2  # only s3 or azure


def test_s3_compatible_endpoints_get_their_own_cache_folder():
    assert S3Store("runs").cache_id == "runs"
    assert S3Store("runs", endpoint_url="http://127.0.0.1:9000").cache_id == "127.0.0.1_9000/runs"
