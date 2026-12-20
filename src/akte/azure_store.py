"""Azure Blob Storage: the methods of S3Store, for one container of a storage account.

It needs the azure extra: pip install 'akte[azure]'. The settings give the account
(azure_account) and the container (bucket). akte.credentials finds the key: an account
key, a SAS token or a connection string.
"""

from __future__ import annotations

import functools
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, TypeVar

from azure.core.credentials import AzureNamedKeyCredential, AzureSasCredential
from azure.core.exceptions import (
    AzureError,
    ClientAuthenticationError,
    HttpResponseError,
    ResourceExistsError,
    ResourceNotFoundError,
)
from azure.storage.blob import BlobPrefix, ContainerClient, ContentSettings, ExponentialRetry

from akte import credentials
from akte.errors import VaultError
from akte.settings import Settings
from akte.store import ProgressCallback

# The same sizes as S3Store: files above 64 MB move in 64 MB blocks, 8 at a time.
# With 64 MB blocks, Azure's limit of 50,000 blocks allows blobs of up to 3.2 TB.
TRANSFER = {
    "max_single_put_size": 64 * 1024**2,
    "max_block_size": 64 * 1024**2,
    "max_single_get_size": 64 * 1024**2,
    "max_chunk_get_size": 64 * 1024**2,
}
CONCURRENCY = 8
NO_KEY = (
    "no Azure key found. Run `akte init --global` to enter an account key or SAS token, "
    "or set AZURE_STORAGE_KEY or AZURE_STORAGE_SAS_TOKEN."
)


def _options() -> dict[str, Any]:
    # A short backoff, as boto3 has. The SDK's default waits 15 seconds before the first retry.
    return {**TRANSFER, "retry_policy": ExponentialRetry(initial_backoff=1, increment_base=2, retry_total=5)}

F = TypeVar("F", bound=Callable[..., Any])


def _code(exc: Exception) -> str:
    """The storage error code, e.g. ContainerNotFound. The SDK gives a string or an enum."""
    code = getattr(exc, "error_code", None)
    return str(getattr(code, "value", code) or "")


def _first_line(text: object) -> str:
    return str(text).strip().splitlines()[0] if str(text).strip() else ""


def _plain_errors(method: F) -> F:
    """Turn Azure SDK errors into one-line VaultErrors that say what to do."""

    @functools.wraps(method)
    def wrapper(self: AzureStore, *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except VaultError:
            raise
        except ClientAuthenticationError as exc:
            raise VaultError(self._refused(exc)) from exc
        except ResourceNotFoundError as exc:
            if _code(exc) == "ContainerNotFound":
                raise VaultError(
                    f"no container {self.bucket!r} in Azure storage account {self.account!r}: "
                    "create it, or change the bucket setting"
                ) from exc
            raise VaultError(f"not found in Azure container {self.bucket}: {args[0] if args else ''}") from exc
        except HttpResponseError as exc:
            if exc.status_code == 403:
                raise VaultError(self._refused(exc)) from exc
            raise VaultError(f"Azure error ({exc.status_code} {_code(exc)}): {_first_line(exc.message)}") from exc
        except AzureError as exc:  # no response: DNS, TLS, timeouts
            raise VaultError(f"can't reach Azure storage at {self.container.url}: {_first_line(exc)}") from exc

    return wrapper  # type: ignore[return-value]


class AzureStore:
    """One container. As in S3Store, `bucket` is its name."""

    def __init__(self, container: ContainerClient, *, source: str = ""):
        self.container = container
        self.bucket = container.container_name
        self.account = container.account_name
        self.source = source  # where the credentials came from, for messages
        self.cache_id = f"azure/{self.account}/{self.bucket}"

    @classmethod
    def from_settings(cls, settings: Settings, secret: credentials.AzureSecret | None = None) -> AzureStore:
        """The container that the settings name. Without a secret, the one that
        akte.credentials finds."""
        secret = secret or credentials.azure_secret(settings)
        if secret is None:
            raise VaultError(NO_KEY)
        if secret and secret.kind == "connection_string":
            try:
                client = ContainerClient.from_connection_string(secret.value, str(settings.bucket), **_options())
            except ValueError as exc:
                raise VaultError(f"the Azure connection string from {secret.source} doesn't work: {exc}") from None
            return cls(client, source=secret.source)
        account = settings.azure_account or secret.account or os.environ.get("AZURE_STORAGE_ACCOUNT")
        if settings.endpoint_url:
            url = settings.endpoint_url.rstrip("/")  # Azurite, or another Azure cloud
            account = account or ContainerClient(url, str(settings.bucket)).account_name
        elif account:
            url = f"https://{account}.blob.core.windows.net"
        else:
            raise VaultError(
                "Azure needs a storage account: run `akte init --global --storage azure --azure-account NAME`, "
                "or set AKTE_AZURE_ACCOUNT"
            )
        credential: Any
        if secret.kind == "account_key":
            credential = AzureNamedKeyCredential(str(account), secret.value)
        else:
            credential = AzureSasCredential(secret.value.lstrip("?"))
        client = ContainerClient(url, str(settings.bucket), credential=credential, **_options())
        return cls(client, source=secret.source)

    def _refused(self, exc: Exception) -> str:
        code = _code(exc) or "AuthenticationFailed"
        if code in ("AuthenticationFailed", "InvalidAuthenticationInfo", "NoAuthenticationInformation"):
            return (
                f"Azure refused {self.source} ({code}): run `akte init --global` to enter another account "
                "key or SAS token"
            )
        return (
            f"Azure denied access to container {self.bucket!r} ({code}): a SAS token needs read, write, "
            "delete and list rights"
        )

    # -- the methods of S3Store ------------------------------------------------------

    @_plain_errors
    def check(self) -> None:
        """Raise if the container is missing or we can't use it. A listing works with a
        container SAS too, which can't read the container's properties."""
        next(iter(self.container.list_blob_names(results_per_page=1)), None)

    @_plain_errors
    def exists(self, key: str) -> bool:
        try:
            self.container.get_blob_client(key).get_blob_properties()
        except ResourceNotFoundError as exc:
            if _code(exc) == "ContainerNotFound":
                raise
            return False
        return True

    @_plain_errors
    def read(self, key: str) -> bytes | None:
        try:
            return self.container.download_blob(key, max_concurrency=CONCURRENCY).readall()
        except ResourceNotFoundError as exc:
            if _code(exc) == "ContainerNotFound":
                raise
            return None

    @_plain_errors
    def write(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self.container.upload_blob(key, data, overwrite=True, content_settings=ContentSettings(content_type=content_type))

    @_plain_errors
    def create(self, key: str, data: bytes, content_type: str = "application/json") -> bool:
        """Write only if the blob doesn't exist yet; False if it already did. The SDK
        sends If-None-Match: *, so two machines can't both create the same blob."""
        try:
            self.container.upload_blob(
                key, data, overwrite=False, content_settings=ContentSettings(content_type=content_type)
            )
        except ResourceExistsError:
            return False
        return True

    @_plain_errors
    def upload(self, path: Path, key: str, callback: ProgressCallback | None = None) -> None:
        path = Path(path)
        with path.open("rb") as fh:
            self.container.upload_blob(
                key,
                fh,
                length=path.stat().st_size,
                overwrite=True,
                max_concurrency=CONCURRENCY,
                progress_hook=_increments(callback),
            )

    @_plain_errors
    def download(self, key: str, path: Path, callback: ProgressCallback | None = None) -> None:
        # As with boto3: write a temporary file, then rename it, so a failed download
        # never leaves a half-written file at `path`.
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            with part.open("wb") as fh:
                stream = self.container.download_blob(
                    key, max_concurrency=CONCURRENCY, progress_hook=_increments(callback)
                )
                stream.readinto(fh)
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)

    @_plain_errors
    def delete(self, key: str) -> None:
        try:
            self.container.delete_blob(key)
        except ResourceNotFoundError as exc:  # as in S3: deleting a missing key is fine
            if _code(exc) == "ContainerNotFound":
                raise

    @_plain_errors
    def list_dirs(self, prefix: str) -> list[str]:
        """Names of the immediate 'folders' under prefix (which must end with '/')."""
        return [
            item.name[len(prefix) :].rstrip("/")
            for item in self.container.walk_blobs(name_starts_with=prefix, delimiter="/")
            if isinstance(item, BlobPrefix)
        ]

    @_plain_errors
    def list_keys(self, prefix: str) -> list[str]:
        return list(self.container.list_blob_names(name_starts_with=prefix))


def _increments(callback: ProgressCallback | None) -> Callable[[int, int | None], None] | None:
    """The SDK reports the bytes moved so far. ProgressCallback wants the bytes just moved."""
    if callback is None:
        return None
    lock = threading.Lock()
    done = 0

    def hook(current: int, total: int | None) -> None:
        nonlocal done
        with lock:
            step, done = current - done, max(done, current)
        if step > 0:
            callback(step)

    return hook

