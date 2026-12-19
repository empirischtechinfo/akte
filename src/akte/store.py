"""Storage backend. Everything S3-specific lives here, so supporting another
backend (local disk, GCS, Azure) means writing one more class with these methods."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError

ProgressCallback = Callable[[int], None]  # called with the number of bytes just transferred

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
    ):
        self.bucket = bucket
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
        session = boto3.Session(profile_name=profile, region_name=region)
        self.client = session.client("s3", endpoint_url=endpoint_url, config=config)

    def check(self) -> None:
        """Raise if the bucket is missing or we can't reach it."""
        self.client.head_bucket(Bucket=self.bucket)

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
