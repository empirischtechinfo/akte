"""The keys that akte asks for, so a machine needs neither the AWS CLI nor the Azure CLI.

`akte init --global` asks for an access key (S3) or an account key or SAS token (Azure),
and saves it in ~/.config/akte/credentials.toml, which only you can read. `akte logout`
deletes it. Keys never go in config.toml or .akte.toml, which people share and commit.
Where akte looks, first to last:

AWS    1. the aws_profile setting (a profile in ~/.aws)
       2. AWS_ACCESS_KEY_ID or AWS_PROFILE in the environment
       3. the saved key
       4. the rest of boto3's chain: ~/.aws, SSO, instance and container roles
Azure  1. AZURE_STORAGE_CONNECTION_STRING, AZURE_STORAGE_KEY or AZURE_STORAGE_SAS_TOKEN
       2. the saved account key or SAS token
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs

import boto3
from botocore.exceptions import BotoCoreError

from akte.errors import VaultError
from akte.settings import Settings, global_config_path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

FIELDS = {
    "aws": ("access_key_id", "secret_access_key"),
    "azure": ("account", "connection_string", "account_key", "sas_token"),
}
AZURE_KINDS = ("connection_string", "account_key", "sas_token")
AWS_VARIABLES = ("AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AWS_DEFAULT_PROFILE")
SAVED_KEY = "the saved key"
# boto3's names for where it found credentials, in words.
BOTO3_SOURCES = {
    "env": "the key in AWS_ACCESS_KEY_ID",
    "shared-credentials-file": "the key in ~/.aws/credentials",
    "config-file": "the key in ~/.aws/config",
    "sso": "your AWS SSO login",
    "iam-role": "the instance role",
    "container-role": "the container role",
}


@dataclass(frozen=True)
class AzureSecret:
    kind: str  # connection_string, account_key or sas_token
    value: str
    account: str | None = None
    source: str = ""  # where it came from, for messages: 'the saved key', 'the key in AZURE_STORAGE_KEY', ...


def credentials_path() -> Path:
    return global_config_path().with_name("credentials.toml")


def load() -> dict[str, dict[str, str]]:
    """The saved keys, by cloud. Unknown keys are left out."""
    path = credentials_path()
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise VaultError(f"can't read {path}: {exc}") from None
    found = {}
    for cloud, keys in FIELDS.items():
        section = data.get(cloud)
        if isinstance(section, dict):
            values = {k: str(v) for k, v in section.items() if k in keys and v}
            if values:
                found[cloud] = values
    return found


def save(cloud: str, values: dict[str, str | None]) -> Path:
    """Replace the saved keys of one cloud."""
    data = load()
    data[cloud] = {k: v for k, v in values.items() if k in FIELDS[cloud] and v}
    return _write(data)


def forget(clouds: tuple[str, ...] = tuple(FIELDS)) -> list[str]:
    """Delete the saved keys of these clouds, and the file when no key is left in it.
    Returns what was deleted, in words that show no secret."""
    data = load()
    deleted = [describe(cloud, data.pop(cloud)) for cloud in clouds if cloud in data]
    if deleted and data:
        _write(data)
    elif deleted:
        credentials_path().unlink()
    return deleted


def describe(cloud: str, values: dict[str, str]) -> str:
    """A saved key in words: 'the saved AWS key AKIA...1234'."""
    if cloud == "aws":
        return f"the saved AWS key {mask(values.get('access_key_id', ''))}".rstrip()
    account = values.get("account")
    return "the saved Azure key" + (f" for storage account {account}" if account else "")


def _write(data: dict[str, dict[str, str]]) -> Path:
    path = credentials_path()
    lines = ["# Written by `akte init --global`. It holds secrets: keep it private. `akte logout` deletes it.\n"]
    for cloud, values in data.items():
        lines.append(f"\n[{cloud}]\n")
        # JSON string escaping is valid TOML basic-string escaping.
        lines += [f"{key} = {json.dumps(value)}\n" for key, value in values.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.unlink(missing_ok=True)
    # Created readable by the owner only, before any secret is written to it.
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
        fh.write("".join(lines))
    tmp.replace(path)
    return path


def aws_keys(settings: Settings) -> dict[str, str] | None:
    """The saved key, unless the settings or the environment name other credentials."""
    if settings.aws_profile or any(os.environ.get(v) for v in AWS_VARIABLES):
        return None  # boto3 finds these itself
    keys = load().get("aws") or {}
    return keys if keys.get("access_key_id") and keys.get("secret_access_key") else None


def aws_source(settings: Settings) -> str | None:
    """Where akte finds AWS credentials now, in words. None: nowhere, so akte must ask."""
    if settings.aws_profile:
        return f"the AWS profile {settings.aws_profile}"
    for variable in AWS_VARIABLES:  # boto3 uses these, whatever akte saved
        if os.environ.get(variable):
            return "the key in AWS_ACCESS_KEY_ID" if variable == "AWS_ACCESS_KEY_ID" else f"the AWS profile in {variable}"
    saved = aws_keys(settings)
    if saved:
        return f"{SAVED_KEY} {mask(saved['access_key_id'])}"
    try:
        found = boto3.Session().get_credentials()
    except BotoCoreError:  # for example a broken ~/.aws/config
        return None
    if found is None:
        return None
    return BOTO3_SOURCES.get(found.method, f"the AWS credentials that boto3 finds ({found.method})")


def azure_secret(settings: Settings) -> AzureSecret | None:
    """An Azure key, SAS token or connection string from the environment, or the saved one."""
    env = os.environ
    account = env.get("AZURE_STORAGE_ACCOUNT") or None
    for kind, variable in zip(AZURE_KINDS, ("AZURE_STORAGE_CONNECTION_STRING", "AZURE_STORAGE_KEY", "AZURE_STORAGE_SAS_TOKEN")):
        if env.get(variable):
            return AzureSecret(kind, env[variable].strip(), account, f"the key in {variable}")
    saved = load().get("azure") or {}
    if saved.get("account") and settings.azure_account and saved["account"] != settings.azure_account:
        return None  # saved for another storage account
    for kind in AZURE_KINDS:
        if saved.get(kind):
            return AzureSecret(kind, saved[kind], saved.get("account"), SAVED_KEY)
    return None


def _connection_string_parts(text: str) -> dict[str, str]:
    return dict(p.strip().split("=", 1) for p in text.split(";") if "=" in p)


def azure_kind(secret: str) -> str:
    """What a pasted Azure secret is: a connection string, a SAS token or an account key.
    (An account key is base64, so it has no ';' or '&' and can't look like the others.)"""
    if {"AccountName", "BlobEndpoint", "SharedAccessSignature"} & set(_connection_string_parts(secret)):
        return "connection_string"
    if {"sig", "sv"} <= set(parse_qs(secret.strip().lstrip("?"))):
        return "sas_token"
    return "account_key"


def connection_string_account(connection_string: str) -> str | None:
    return _connection_string_parts(connection_string).get("AccountName") or None


def mask(key_id: str) -> str:
    """An access key ID with only its first and last 4 characters, for messages."""
    return f"{key_id[:4]}...{key_id[-4:]}" if len(key_id) > 8 else key_id


def aws_cli_installed() -> bool:
    return shutil.which("aws") is not None
