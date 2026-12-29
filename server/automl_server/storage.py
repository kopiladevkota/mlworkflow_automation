"""Encrypted file storage on a local disk or any S3-compatible service.

Files are sealed in 4 MB frames with AES-256-GCM, so a 1 GB upload never sits in
memory. The frame number and an 'is last' flag are authenticated with each frame,
which means that frames cannot be reordered, dropped or cut off unnoticed.
"""

from __future__ import annotations

import base64
import os
import shutil
import struct
import tempfile
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .config import get_config

FRAME = 4 * 1024 * 1024
MAGIC = b"AML1"


class Sealer:
    def __init__(self, keys: list[str]):
        self.keys = [AESGCM(base64.urlsafe_b64decode(k)) for k in keys]

    def seal(self, source: BinaryIO, target: BinaryIO) -> None:
        prefix, index = os.urandom(7), 0
        target.write(MAGIC + prefix)
        frame = source.read(FRAME)
        while True:
            following = source.read(FRAME)
            last = not following
            tag = struct.pack(">I?", index, last)
            target.write(self.keys[0].encrypt(prefix + tag, frame, None))
            if last:
                return
            frame, index = following, index + 1

    def open(self, source: BinaryIO) -> Iterator[bytes]:
        if source.read(4) != MAGIC:
            raise ValueError("Not a sealed file.")
        prefix, index, key = source.read(7), 0, None
        frame = source.read(FRAME + 16)
        while True:
            following = source.read(FRAME + 16)
            tag = struct.pack(">I?", index, not following)
            for candidate in [key] if key else self.keys:
                try:
                    plain = candidate.decrypt(prefix + tag, frame, None)
                    key = candidate
                    break
                except InvalidTag:
                    continue
            else:
                raise ValueError("The stored file is damaged or was changed.")
            yield plain
            if not following:
                return
            frame, index = following, index + 1


class LocalStore:
    def __init__(self, root: str):
        self.root = Path(root).resolve()

    def _path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Bad storage name.")
        return path

    def put(self, name: str, source: BinaryIO) -> None:
        path = self._path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            shutil.copyfileobj(source, temporary)
        os.replace(temporary.name, path)  # readers see the old file or the new one, never half of one

    def get(self, name: str) -> BinaryIO:
        return open(self._path(name), "rb")

    def delete_prefix(self, prefix: str) -> None:
        shutil.rmtree(self._path(prefix), ignore_errors=True)


class S3Store:
    def __init__(self, bucket: str, prefix: str, endpoint: str | None):
        import boto3

        self.bucket, self.prefix = bucket, prefix.strip("/")
        self.client = boto3.client("s3", endpoint_url=endpoint)

    def _key(self, name: str) -> str:
        return f"{self.prefix}/{name}".lstrip("/")

    def put(self, name: str, source: BinaryIO) -> None:
        self.client.upload_fileobj(source, self.bucket, self._key(name))

    def get(self, name: str) -> BinaryIO:
        temporary = tempfile.TemporaryFile()  # noqa: SIM115 - the caller closes it
        self.client.download_fileobj(self.bucket, self._key(name), temporary)
        temporary.seek(0)
        return temporary

    def delete_prefix(self, prefix: str) -> None:
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self._key(prefix).rstrip("/") + "/"
        )
        for page in pages:
            keys = [{"Key": item["Key"]} for item in page.get("Contents", [])]
            if keys:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})


class Vault:
    """What the rest of the server uses: names in, plain bytes out, ciphertext at rest."""

    def __init__(self, store, sealer: Sealer):
        self.store, self.sealer = store, sealer

    def put(self, name: str, source: BinaryIO) -> None:
        with tempfile.TemporaryFile() as sealed:
            self.sealer.seal(source, sealed)
            sealed.seek(0)
            self.store.put(name, sealed)

    def copy_to(self, name: str, target: BinaryIO) -> None:
        with self.store.get(name) as sealed:
            for frame in self.sealer.open(sealed):
                target.write(frame)

    def read(self, name: str) -> bytes:
        with self.store.get(name) as sealed:
            return b"".join(self.sealer.open(sealed))

    def delete_prefix(self, prefix: str) -> None:
        self.store.delete_prefix(prefix)


@lru_cache
def get_vault() -> Vault:
    config = get_config()
    if config.storage.startswith("s3://"):
        bucket, _, prefix = config.storage[5:].partition("/")
        store = S3Store(bucket, prefix, config.s3_endpoint)
    else:
        store = LocalStore(config.storage)
    return Vault(store, Sealer(config.encryption_keys))
