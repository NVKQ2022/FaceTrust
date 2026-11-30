"""
Tests for persistent gallery storage: SQLiteStorage, URI auto-parsing,
and MemoryStorage compressed .npz snapshots.
"""

import numpy as np
import pytest

from facetrust.backends.storage.memory import MemoryStorage
from facetrust.backends.storage.sqlite import SQLiteStorage
from facetrust.core.registry import ModelRegistry


def _unit_vec(index: int) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[index] = 1.0
    return v


def test_memory_storage_snapshot_save_and_load(tmp_path):
    snapshot = tmp_path / "gallery.npz"
    store1 = MemoryStorage()
    store1.enroll("alice", _unit_vec(0))
    store1.enroll("alice", _unit_vec(1))
    store1.enroll("bob", _unit_vec(2))
    store1.save(snapshot)

    assert snapshot.exists()

    store2 = MemoryStorage()
    loaded_count = store2.load(snapshot)
    assert loaded_count == 2
    assert store2.list_identities() == ["alice", "bob"]
    assert store2.search(_unit_vec(1), top_k=1, threshold=0.90)[0].identity_id == "alice"
    assert store2.search(_unit_vec(2), top_k=1, threshold=0.90)[0].identity_id == "bob"


def test_sqlite_storage_persistence_and_eviction(tmp_path):
    db_file = tmp_path / "faces.db"
    s1 = SQLiteStorage(db_path=db_file, max_templates_per_identity=2)
    s1.enroll("alice", _unit_vec(0))
    s1.enroll("alice", _unit_vec(1))
    s1.enroll("alice", _unit_vec(2))  # evicts _unit_vec(0)
    s1.enroll("bob", _unit_vec(3))
    assert s1.count() == 2
    assert s1.list_identities() == ["alice", "bob"]
    s1.close()

    # Re-open fresh connection to confirm disk persistence
    s2 = SQLiteStorage(db_path=db_file)
    try:
        assert s2.count() == 2
        assert s2.search(_unit_vec(0), top_k=1, threshold=0.50) == []
        m = s2.search(_unit_vec(2), top_k=1, threshold=0.90)
        assert len(m) == 1 and m[0].identity_id == "alice"
        assert m[0].similarity == pytest.approx(1.0)
        assert s2.get("alice") is not None

        assert s2.delete("alice") is True
        assert s2.delete("alice") is False
        assert s2.count() == 1
        s2.clear()
        assert s2.count() == 0
    finally:
        s2.close()


def test_registry_sqlite_uri_resolution(tmp_path):
    db_file = tmp_path / "uri_gallery.db"
    store = ModelRegistry.create_storage(f"sqlite:///{db_file}")
    try:
        assert isinstance(store, SQLiteStorage)
        store.enroll("charlie", _unit_vec(4))
        assert store.count() == 1
    finally:
        store.close()

    mem_sqlite = ModelRegistry.create_storage("sqlite:///:memory:")
    assert isinstance(mem_sqlite, SQLiteStorage)
    mem_sqlite.close()


def test_storage_dimension_validation():
    mem = MemoryStorage()
    mem.enroll("alice", _unit_vec(0))
    wrong_dim = np.ones(128, dtype=np.float32)

    with pytest.raises(ValueError, match="dimension mismatch"):
        mem.enroll("bob", wrong_dim)
    with pytest.raises(ValueError, match="dimension mismatch"):
        mem.search(wrong_dim)


def test_sqlite_storage_encryption_at_rest(tmp_path):
    fernet_mod = pytest.importorskip("cryptography.fernet")
    key = fernet_mod.Fernet.generate_key()
    db_file = tmp_path / "encrypted.db"

    s1 = SQLiteStorage(db_path=db_file, encryption_key=key)
    s1.enroll("alice", _unit_vec(0))
    row = s1._conn.execute("SELECT embedding FROM face_templates").fetchone()
    # Encrypted ciphertext must differ in size from raw 512*4=2048 byte float32 array
    assert len(row[0]) != 512 * 4
    s1.close()

    s2 = SQLiteStorage(db_path=db_file, encryption_key=key)
    try:
        matches = s2.search(_unit_vec(0), top_k=1, threshold=0.90)
        assert len(matches) == 1 and matches[0].identity_id == "alice"
    finally:
        s2.close()
