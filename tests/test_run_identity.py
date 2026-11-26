"""Run identity: status, downloads and resets must never be mixed across runs.

These tests pin down three invariants:

* every status snapshot describes exactly one training (progress, running/
  finished state and download eligibility never come from different runs);
* a download is served only for the training the page is displaying, even
  when a reset/replacement run used the same CSV, seed and epochs;
* reads and weight packaging never block another tab from resetting a
  finished training and starting the next one;
* a service restart (fresh Trainer / Flask module) still lets a refreshed
  page download the weights of the completed run.
"""

from __future__ import annotations

import importlib
import io
import json
import os
import sys
import tempfile
import threading
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from trainer import (CHECKPOINT_NAME, STATUS_NAME, Trainer,  # noqa: E402
                     TrainingError, StaleRunError, load_csv, fingerprint)


def _finished_trainer(data_dir, csv_path, seed=42, epochs=1):
    t = Trainer(data_dir)
    t.start(csv_path, seed, epochs)
    t.join(timeout=60)
    st = t.status()
    assert st["finished"] is True and st["running"] is False
    return t, st


def test_status_file_from_another_run_is_ignored(tmp_path, csv_factory,
                                                 paths):
    """A stale status.json (old progress + running=true) must not leak."""
    csv_path = csv_factory(name="mix.csv")
    data_dir = str(paths["root"] / "mix")
    t, st = _finished_trainer(data_dir, csv_path)
    checkpoint_run = st["run_id"]
    saved = st["total_batches_saved"]

    # Simulate an older tab's leftover status file: different run id, claims
    # to be running, and carries a much larger progress number.
    stale = {
        "run_id": "stale-old-run",
        "running": True,
        "finished": False,
        "error": None,
        "total_batches_saved": saved + 9999,
        "has_weights": False,
    }
    with open(os.path.join(data_dir, STATUS_NAME), "w") as fh:
        json.dump(stale, fh)

    snap = t.status()
    # Everything must come from the checkpoint/run the trainer currently
    # owns, not from the stale file.
    assert snap["run_id"] == checkpoint_run
    assert snap["running"] is False
    assert snap["finished"] is True
    assert snap["has_weights"] is True
    assert snap["total_batches_saved"] == saved
    assert snap["error"] is None


def test_same_run_status_file_does_not_override_checkpoint(tmp_path,
                                                           csv_factory,
                                                           paths):
    """Even a same-run status file with bogus progress cannot change whose
    state the snapshot reports: running/eligibility stay tied to the
    checkpoint and the live worker marker."""
    csv_path = csv_factory(name="same.csv")
    data_dir = str(paths["root"] / "same")
    t, st = _finished_trainer(data_dir, csv_path)

    bogus = {
        "run_id": st["run_id"],
        "running": True,
        "finished": False,
        "error": None,
        "total_batches_saved": 123456,
        "has_weights": False,
    }
    with open(os.path.join(data_dir, STATUS_NAME), "w") as fh:
        json.dump(bogus, fh)

    snap = t.status()
    assert snap["run_id"] == st["run_id"]
    assert snap["running"] is False
    assert snap["finished"] is True
    assert snap["has_weights"] is True
    assert snap["total_batches_saved"] == st["total_batches_saved"]


def test_stale_download_after_reset_requires_refresh(tmp_path, csv_factory,
                                                     paths):
    csv_path = csv_factory(name="resetdl.csv")
    data_dir = str(paths["root"] / "resetdl")
    t, st = _finished_trainer(data_dir, csv_path)

    blob = t.weights_for(st["run_id"])
    assert blob is not None
    manifest = np.load(io.BytesIO(blob))
    assert str(manifest["run_id"]) == st["run_id"]

    t.reset()
    # A page still displaying the old results asks for that run id.
    with pytest.raises(StaleRunError, match="刷新"):
        t.weights_for(st["run_id"])
    assert t.status() is None


def test_retrain_with_same_inputs_rejects_old_run_download(tmp_path,
                                                           csv_factory,
                                                           paths):
    """Reset + retrain with identical CSV/seed/epochs yields a *new* run;
    the old page's download must be refused rather than served the new
    weights."""
    csv_path = csv_factory(name="retrain.csv")
    data_dir = str(paths["root"] / "retrain")
    t, first = _finished_trainer(data_dir, csv_path)
    old_run = first["run_id"]

    t.reset()
    t.start(csv_path, 42, 1)  # same CSV, seed and epochs
    t.join(timeout=60)
    second = t.status()
    new_run = second["run_id"]
    assert new_run != old_run

    with pytest.raises(StaleRunError, match="刷新"):
        t.weights_for(old_run)

    blob = t.weights_for(new_run)
    assert blob is not None
    manifest = np.load(io.BytesIO(blob))
    assert str(manifest["run_id"]) == new_run
    # The retrained run really is the new owner of the file.
    assert str(manifest["csv_hash"]) == second["csv_hash"]


def test_unfinished_run_has_no_download_entitlement(tmp_path, csv_factory,
                                                    paths, monkeypatch):
    """`has_weights` and `weights_for` must agree within one snapshot."""
    csv_path = csv_factory(name="unfinished.csv", n=4000, pixels=40)
    data_dir = str(paths["root"] / "unfinished")
    t = Trainer(data_dir)
    t._crash_point = "after_save"  # not used; we only want a live run
    t.start(csv_path, 1, 3)
    try:
        snap = t.status()
        assert snap is not None
        assert snap["running"] is True
        assert snap["has_weights"] is False and snap["finished"] is False
        # Downloading an in-progress run is not allowed, with or without id.
        assert t.weights_for() is None
        assert t.weights_for(snap["run_id"]) is None
    finally:
        t.join(timeout=120)
    snap = t.status()
    if snap["finished"]:
        assert t.weights_for(snap["run_id"]) is not None


def test_reset_and_new_start_not_blocked_by_weight_packaging(
        tmp_path, csv_factory, paths, monkeypatch):
    """While another tab is unpacking/re-packing a finished checkpoint, this
    tab can still reset it and start the next training."""
    from trainer import Trainer as TrainerCls

    csv_path = csv_factory(name="conc.csv")
    data_dir = str(paths["root"] / "conc")
    t, st = _finished_trainer(data_dir, csv_path)
    old_run = st["run_id"]

    entered = threading.Event()
    release = threading.Event()
    original = TrainerCls._parse_checkpoint

    def slow_parse(self, fh):
        entered.set()
        release.wait(timeout=15)
        return original(self, fh)

    # Only this trainer's reads block, simulating a slow download while the
    # rest of the process (other tab's requests) stays responsive.
    t._parse_checkpoint = types.MethodType(slow_parse, t)

    result = {}

    def download():
        try:
            result["blob"] = t.weights_for(old_run)
        except BaseException as exc:  # noqa: BLE001 - surfaced in the assert
            result["error"] = exc

    reader = threading.Thread(target=download)
    reader.start()
    assert entered.wait(timeout=5), "download never entered checkpoint read"

    # A concurrent tab resets the finished run and starts the next training
    # without waiting for the read to finish.
    t.reset()
    res = t.start(csv_path, 43, 1)
    assert res["mode"] == "start"
    assert res["run_id"] != old_run

    release.set()
    reader.join(timeout=15)
    assert "error" not in result, result.get("error")
    blob = result["blob"]
    assert blob is not None
    manifest = np.load(io.BytesIO(blob))
    # The in-flight download was packed entirely from the old checkpoint.
    assert str(manifest["run_id"]) == old_run

    t.join(timeout=60)


def test_restart_keeps_run_identity_and_download(tmp_path, csv_factory,
                                                 paths):
    """A fresh Trainer (= service restart) sees the completed run as
    finished/not running and still serves its weights for the run id a
    refreshed page receives."""
    csv_path = csv_factory(name="restart.csv")
    data_dir = str(paths["root"] / "restart")
    t1, st = _finished_trainer(data_dir, csv_path)
    run_id = st["run_id"]

    # New process: no thread, no in-memory state.
    t2 = Trainer(data_dir)
    snap = t2.status()
    assert snap["run_id"] == run_id
    assert snap["finished"] is True and snap["running"] is False
    assert snap["has_weights"] is True
    assert snap["total_batches_saved"] == st["total_batches_saved"]
    assert t2.weights_for(run_id) is not None
    # A page from *before* the restart cannot prove its run if data was reset
    # meanwhile -- but a still-current run id must work, which it does.

    # Third instance must agree too (identity is persisted, not per-object).
    assert Trainer(data_dir).status()["run_id"] == run_id


def test_legacy_checkpoint_without_run_id_is_stable(tmp_path, csv_factory,
                                                    paths):
    """Checkpoints written before run ids existed get a stable derived id so
    a refreshed page can still download after a restart."""
    csv_path = csv_factory(name="legacy.csv")
    data_dir = str(paths["root"] / "legacy")
    t, st = _finished_trainer(data_dir, csv_path)
    run_id = st["run_id"]

    # Strip run_id from the on-disk checkpoint to emulate an old archive.
    path = os.path.join(data_dir, CHECKPOINT_NAME)
    with np.load(path, allow_pickle=False) as data:
        payload = {k: data[k] for k in data.files if k != "run_id"}
    with open(path, "wb") as fh:
        np.savez(fh, **payload)
    # Remove the status file too: everything must come from the checkpoint.
    os.unlink(os.path.join(data_dir, STATUS_NAME))

    snap = Trainer(data_dir).status()
    assert snap["run_id"].startswith("legacy-")
    assert snap["run_id"] != run_id
    assert snap["finished"] is True and snap["running"] is False
    assert Trainer(data_dir).status()["run_id"] == snap["run_id"]
    assert Trainer(data_dir).weights_for(snap["run_id"]) is not None


# ---------------------------------------------------------------------------
# HTTP-level behaviour
# ---------------------------------------------------------------------------
def test_http_stale_download_reports_refresh(tmp_path, csv_factory,
                                             monkeypatch):
    data_dir = tmp_path / "webdata"
    data_dir.mkdir()
    monkeypatch.setenv("TRAINER_DATA_DIR", str(data_dir))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    import web as web_module
    web = importlib.reload(web_module)
    web.app.config.update(TESTING=True)
    client = web.app.test_client()

    csv_path = csv_factory(name="httpdl.csv")
    with open(csv_path, "rb") as fh:
        data = {"csv": (io.BytesIO(fh.read()), "train.csv"),
                "seed": "42", "epochs": "1"}
    assert client.post("/api/train", data=data,
                       content_type="multipart/form-data").get_json()["ok"]
    web.trainer.join(timeout=60)

    st = client.get("/api/status").get_json()["status"]
    assert st["finished"] is True and st["running"] is False
    assert st["has_weights"] is True
    old_run = st["run_id"]

    r = client.get("/api/weights", query_string={"run_id": old_run})
    assert r.status_code == 200
    manifest = np.load(io.BytesIO(r.data))
    assert str(manifest["run_id"]) == old_run

    # Reset, then a page still showing the old results tries to download.
    assert client.post("/api/reset").get_json()["ok"] is True
    assert client.get("/api/status").get_json()["status"] is None
    r = client.get("/api/weights", query_string={"run_id": old_run})
    assert r.status_code == 409
    body = r.get_json()
    assert body["ok"] is False and body["refresh_required"] is True
    assert "刷新" in body["error"]


def test_http_download_after_service_restart(tmp_path, csv_factory,
                                             monkeypatch):
    data_dir = tmp_path / "webdata"
    data_dir.mkdir()
    monkeypatch.setenv("TRAINER_DATA_DIR", str(data_dir))
    import web as web_module

    web1 = importlib.reload(web_module)
    web1.app.config.update(TESTING=True)
    client1 = web1.app.test_client()

    csv_path = csv_factory(name="httprestart.csv")
    with open(csv_path, "rb") as fh:
        data = {"csv": (io.BytesIO(fh.read()), "train.csv"),
                "seed": "42", "epochs": "1"}
    assert client1.post("/api/train", data=data,
                        content_type="multipart/form-data").get_json()["ok"]
    web1.trainer.join(timeout=60)
    st1 = client1.get("/api/status").get_json()["status"]
    run_id = st1["run_id"]
    assert st1["finished"] is True and st1["has_weights"] is True

    # Simulate a service restart: a brand-new module/Trainer over the same
    # persistent data directory (the Docker volume).
    web2 = importlib.reload(web_module)
    web2.app.config.update(TESTING=True)
    client2 = web2.app.test_client()

    st2 = client2.get("/api/status").get_json()["status"]
    assert st2["run_id"] == run_id
    assert st2["finished"] is True and st2["running"] is False
    assert st2["has_weights"] is True
    assert st2["total_batches_saved"] == st1["total_batches_saved"]

    r = client2.get("/api/weights", query_string={"run_id": run_id})
    assert r.status_code == 200
    manifest = np.load(io.BytesIO(r.data))
    assert str(manifest["run_id"]) == run_id
    assert str(manifest["csv_hash"]) == st2["csv_hash"]
