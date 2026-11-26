"""End-to-end HTTP tests against the Flask app."""

from __future__ import annotations

import io
import os
import sys
import tempfile

import numpy as np
import pytest

# web.py builds its data directory at import time; point it somewhere writable
# before importing. Individual tests override it via their own temp dir.
os.environ.setdefault("TRAINER_DATA_DIR", tempfile.mkdtemp(prefix="webdata-"))

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import web as web_module  # noqa: E402
from trainer import Trainer  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    data_dir = tmp_path / "webdata"
    data_dir.mkdir()
    monkeypatch.setenv("TRAINER_DATA_DIR", str(data_dir))
    # Reload the app module so module-level paths pick up the isolated dir.
    import importlib
    web = importlib.reload(web_module)
    web.app.config.update(TESTING=True)
    yield web.app.test_client()
    # Stop any background worker before the temp directory is torn down.
    web.trainer.join(timeout=60)


def _post_train(client, csv_path, seed=42, epochs=1):
    with open(csv_path, "rb") as fh:
        data = {
            "csv": (io.BytesIO(fh.read()), "train.csv"),
            "seed": str(seed),
            "epochs": str(epochs),
        }
    return client.post("/api/train", data=data,
                       content_type="multipart/form-data")


def test_full_lifecycle(client, csv_path):
    # Empty status initially.
    r = client.get("/api/status")
    assert r.get_json()["status"] is None

    r = _post_train(client, csv_path, seed=42, epochs=1)
    body = r.get_json()
    assert body["ok"] is True
    assert body["mode"] == "start"

    # Poll until finished.
    for _ in range(100):
        st = client.get("/api/status").get_json()["status"]
        if st and st["finished"] and not st["running"]:
            break
    else:
        pytest.fail("training did not finish")

    assert st["total_batches_saved"] > 0
    assert st["error"] is None

    # Weight download available and well-formed.
    r = client.get("/api/weights")
    assert r.status_code == 200
    assert r.headers["Content-Disposition"].startswith("attachment")
    blob = np.load(io.BytesIO(r.data))
    assert blob["weights"].shape[1] == 10
    assert blob["bias"].shape == (10,)
    assert str(blob["csv_hash"]) == st["csv_hash"]

    # Finished run rejects another start.
    r = _post_train(client, csv_path)
    assert r.status_code == 400
    assert "已完成" in r.get_json()["error"]


def test_missing_file_rejected(client):
    r = client.post("/api/train", data={"seed": "1", "epochs": "1"},
                    content_type="multipart/form-data")
    assert r.status_code == 400
    assert "CSV" in r.get_json()["error"]


def _wait_idle(client, tries=200):
    import time
    for _ in range(tries):
        st = client.get("/api/status").get_json()["status"]
        if st and not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("training did not become idle")


def test_changed_csv_resume_rejected_over_http(client, csv_factory):
    # Build an *unfinished* checkpoint without hard-killing this process:
    # run one short epoch, then flip the finished flag back via a fresh
    # trainer reset + partial run simulated by editing checkpoint metadata.
    import numpy as np
    csv1 = csv_factory(name="a.csv", seed=1)
    client.post("/api/reset")
    r = _post_train(client, csv1, seed=42, epochs=1)
    assert r.get_json()["mode"] == "start"
    st = _wait_idle(client)
    assert st["finished"] is True

    # Reopen the checkpoint and mark it unfinished with more epochs pending,
    # which is exactly the on-disk shape of a mid-training checkpoint.
    import importlib
    w = importlib.import_module("web")
    state = w.trainer.load_checkpoint()
    state.finished = False
    state.epochs = 5
    w.trainer.save_checkpoint(state)
    w.trainer._write_status(state, running=False, error=None)

    st = client.get("/api/status").get_json()["status"]
    assert st["finished"] is False
    saved_hash = st["csv_hash"]
    saved_batches = st["total_batches_saved"]
    assert saved_batches >= 1

    # A different CSV must be rejected over HTTP and progress preserved.
    csv2 = csv_factory(name="b.csv", seed=99)
    r = _post_train(client, csv2, seed=42, epochs=5)
    assert r.status_code == 400
    assert "不一致" in r.get_json()["error"]

    st2 = client.get("/api/status").get_json()["status"]
    assert st2["csv_hash"] == saved_hash
    assert st2["total_batches_saved"] == saved_batches

    # The original CSV still resumes cleanly and finishes.
    r = _post_train(client, csv1, seed=42, epochs=5)
    assert r.get_json()["mode"] == "resume"
    st3 = _wait_idle(client)
    assert st3["finished"] is True


def test_reset_endpoint(client, csv_path):
    assert client.post("/api/reset").get_json()["ok"] is True
    _post_train(client, csv_path)
    for _ in range(100):
        st = client.get("/api/status").get_json()["status"]
        if st and not st["running"]:
            break
    assert client.post("/api/reset").get_json()["ok"] is True
    assert client.get("/api/status").get_json()["status"] is None


def test_weights_unavailable_before_training(client):
    r = client.get("/api/weights")
    assert r.status_code == 409


def test_index_page_renders(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "训练".encode() in r.data


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}
