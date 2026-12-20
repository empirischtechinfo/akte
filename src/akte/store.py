"""Storage backends. Vault calls only the methods of Store, so another backend
(local disk, GCS, ...) means one more class with these methods. S3Store is here,
AzureStore is in akte.azure_store, and open_store() picks one from the settings."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol
from urllib.parse import urlsplit

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError

from akte import credentials
from akte.errors import VaultError
from akte.settings import STORAGES, Settings

ProgressCallback = Callable[[int], None]  # called with the number of bytes just transferred


class Store(Protocol):
    bucket: str  # the bucket or container name
    cache_id: str  # a folder name for the local cache, unique to this bucket or container

    def check(self) -> None: ...
    def exists(self, key: str) -> bool: ...
    def read(self, key: str) -> bytes | None: ...
    def write(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    def create(self, key: str, data: bytes, content_type: str = "application/json") -> bool: ...
    def upload(self, path: Path, key: str, callback: ProgressCallback | None = None) -> None: ...
    def download(self, key: str, path: Path, callback: ProgressCallback | None = None) -> None: ...
    def delete(self, key: str) -> None: ...
    def list_dirs(self, prefix: str) -> list[str]: ...
    def list_keys(self, prefix: str) -> list[str]: ...


def open_store(settings: Settings) -> Store:
    """The store that the settings name: an S3 bucket, or an Azure container."""
    storage = (settings.storage or "s3").lower()
    if storage not in STORAGES:
        raise VaultError(f"unknown storage {settings.storage!r}: use s3 (AWS or S3-compatible) or azure")
    if storage == "azure":
        return azure_store(settings)
    return S3Store(
        str(settings.bucket),
        profile=settings.aws_profile,
        region=settings.region,
        endpoint_url=settings.endpoint_url,
        keys=credentials.aws_keys(settings),
    )


def azure_store(settings: Settings, secret: credentials.AzureSecret | None = None) -> Store:
    """The Azure container that the settings name, with this secret, or with the one
    that akte.credentials finds. The Azure SDK is loaded only here."""
    try:
        from akte.azure_store import AzureStore
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("azure"):
            raise
        raise VaultError("Azure storage needs the azure extra: pip install 'akte[azure]'") from exc
    return AzureStore.from_settings(settings, secret)

# Files above 64 MB move in parallel 64 MB parts (multipart upload / ranged download).
TRANSFER = TransferConfig(
    multipart_threshold=64 * 1024**2,
    multipart_chunksize=64 * 1024**2,
    max_concurrency=8,
)
_MISSING = {"404", "NoSuchKey", "NotFound"}


class S3Store:
    def __init__(
        self,
        bucket: str,
        *,
        profile: str | None = None,
        region: str | None = None,
        endpoint_url: str | None = None,
        keys: dict[str, str] | None = None,
    ):
        """keys: access_key_id and secret_access_key, as `akte init --global` saves them.
        Without keys, boto3's own credential chain is used."""
        self.bucket = bucket
        # S3-compatible servers can have buckets of the same name as AWS: keep their caches apart.
        host = urlsplit(endpoint_url).netloc.replace(":", "_") if endpoint_url else ""
        self.cache_id = f"{host}/{bucket}" if host else bucket
        config = Config(retries={"max_attempts": 10, "mode": "adaptive"})
        if endpoint_url:
            # botocore >= 1.36 sends extra integrity checksums by default, which some
            # S3-compatible servers reject. Only send them when an API requires it.
            config = config.merge(
                Config(
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                )
            )
        keys = keys or {}
        self.session = boto3.Session(
            aws_access_key_id=keys.get("access_key_id"),
            aws_secret_access_key=keys.get("secret_access_key"),
            profile_name=profile,
            region_name=region,
        )
        self.client = self.session.client("s3", endpoint_url=endpoint_url, config=config)

    def check(self) -> None:
        """Raise if the bucket is missing or we can't reach it."""
        self.client.head_bucket(Bucket=self.bucket)

    def region(self) -> str | None:
        """Check the bucket, and return its region: AWS names it in a response header.
        (boto3 follows the redirect when the client's region is not the bucket's.)"""
        response = self.client.head_bucket(Bucket=self.bucket)
        return response.get("ResponseMetadata", {}).get("HTTPHeaders", {}).get("x-amz-bucket-region")

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in _MISSING:
                return False
            raise
        return True

    def read(self, key: str) -> bytes | None:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in _MISSING:
                return None
            raise

    def write(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def create(self, key: str, data: bytes, content_type: str = "application/json") -> bool:
        """Write only if the key doesn't exist yet; False if it already did.

        Uses an S3 conditional write (If-None-Match), so two machines can't both
        create the same object."""
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=data, ContentType=content_type, IfNoneMatch="*"
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code in ("PreconditionFailed", "412", "ConditionalRequestConflict"):
                return False
            if code != "NotImplemented":
                raise
            # Some S3-compatible stores lack conditional writes: check, then write.
            if self.exists(key):
                return False
            self.write(key, data, content_type)
        return True

    def upload(self, path: Path, key: str, callback: ProgressCallback | None = None) -> None:
        self.client.upload_file(str(path), self.bucket, key, Config=TRANSFER, Callback=callback)

    def download(self, key: str, path: Path, callback: ProgressCallback | None = None) -> None:
        # boto3 writes to a temporary file and renames it, so a failed download
        # never leaves a half-written file at `path`.
        path.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(path), Config=TRANSFER, Callback=callback)

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def list_dirs(self, prefix: str) -> list[str]:
        """Names of the immediate 'folders' under prefix (which must end with '/')."""
        names: list[str] = []
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix, Delimiter="/"
        )
        for page in pages:
            names += [p["Prefix"][len(prefix) :].rstrip("/") for p in page.get("CommonPrefixes", [])]
        return names

    def list_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            keys += [obj["Key"] for obj in page.get("Contents", [])]
        return keys
