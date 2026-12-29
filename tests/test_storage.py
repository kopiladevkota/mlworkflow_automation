import base64
import io
import os

import pytest

from automl_server.db import Audit, Shards, user_id_for
from automl_server.storage import FRAME, LocalStore, S3Store, Sealer, Vault


def key() -> str:
    return base64.urlsafe_b64encode(os.urandom(32)).decode()


@pytest.mark.parametrize("size", [0, 1, FRAME, FRAME + 1, 2 * FRAME + 5])
def test_round_trip(tmp_path, size):
    vault, data = Vault(LocalStore(tmp_path), Sealer([key()])), os.urandom(size)
    vault.put("u/d/data", io.BytesIO(data))
    assert vault.read("u/d/data") == data


def test_tampering_truncation_and_wrong_key_are_caught(tmp_path):
    sealer, store = Sealer([key()]), LocalStore(tmp_path)
    vault = Vault(store, sealer)
    vault.put("f", io.BytesIO(os.urandom(2 * FRAME)))
    sealed = (tmp_path / "f").read_bytes()
    flipped = sealed[:-1] + bytes([sealed[-1] ^ 1])
    for damaged in (flipped, sealed[: 11 + FRAME + 16]):
        (tmp_path / "f").write_bytes(damaged)
        with pytest.raises(ValueError, match="damaged"):
            vault.read("f")
    (tmp_path / "f").write_bytes(sealed)
    with pytest.raises(ValueError, match="damaged"):
        Vault(store, Sealer([key()])).read("f")


def test_key_rotation(tmp_path):
    old, new, store = key(), key(), LocalStore(tmp_path)
    Vault(store, Sealer([old])).put("f", io.BytesIO(b"kept"))
    assert Vault(store, Sealer([new, old])).read("f") == b"kept"


def test_paths_cannot_escape(tmp_path):
    with pytest.raises(ValueError, match="Bad"):
        LocalStore(tmp_path / "in").get("../secret")


def test_s3(monkeypatch):
    moto = pytest.importorskip("moto")
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        store = S3Store("bucket", "automl", None)
        store.client.create_bucket(Bucket="bucket")
        vault = Vault(store, Sealer([key()]))
        vault.put("u/d/data", io.BytesIO(b"hello"))
        assert vault.read("u/d/data") == b"hello"
        vault.delete_prefix("u/d")
        assert "Contents" not in store.client.list_objects_v2(Bucket="bucket")


def test_shards_are_even_and_stable():
    ids = [user_id_for(f"{i}@example.com") for i in range(6000)]
    three, four = Shards(["sqlite://"] * 3), Shards(["sqlite://"] * 4)
    before, after = [three.index(i) for i in ids], [four.index(i) for i in ids]
    assert all(1800 < before.count(s) < 2200 for s in range(3))
    moved = sum(a != b for a, b in zip(before, after, strict=True)) / len(ids)
    assert 0.2 < moved < 0.3  # the ideal is 1/4, and every moved user went to the new shard
    assert all(b == 3 for a, b in zip(before, after, strict=True) if a != b)


def test_reads_go_to_the_replica(tmp_path):
    shards = Shards([f"sqlite:///{tmp_path}/w.db"], [[f"sqlite:///{tmp_path}/r.db"]])
    shards.create_all()
    from automl_server.db import Base

    Base.metadata.create_all(shards.readers[0][0])
    with shards.write("u") as db:
        db.add(Audit(user_id="u", action="a", subject="s"))
    with shards.read("u") as db:
        assert db.query(Audit).count() == 0  # the stand-in replica never receives the write
    with shards.read("u", fresh=True) as db:
        assert db.query(Audit).count() == 1
