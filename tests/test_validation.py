"""Input validation and resume-protection tests."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from trainer import (BATCH_SIZE, Trainer, TrainingError, fingerprint,
                     load_csv)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "crash_runner.py")


def _crashed_checkpoint(data_dir, csv_path, seed=42, epochs=3):
    """Create an unfinished checkpoint via a hard-crashed helper process."""
    cmd = [sys.executable, "-I", RUNNER, data_dir, csv_path,
           str(seed), str(epochs), "after_save"]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          timeout=120, env=env)
    assert proc.returncode == 7, proc.stderr


# ---------------------------------------------------------------------------
# CSV validation
# ---------------------------------------------------------------------------
def _write(path, rows, fmt="%s"):
    np.savetxt(path, np.array(rows), delimiter=",", fmt=fmt)


def test_load_valid_csv(tmp_path):
    p = tmp_path / "ok.csv"
    _write(p, [[1, 0, 255], [0, 12, 30]], fmt="%d")
    labels, pixels = load_csv(str(p))
    np.testing.assert_array_equal(labels, [1, 0])
    assert pixels.shape == (2, 2)
    assert pixels.max() == 1.0
    assert pixels.min() == 0.0


def test_label_out_of_range(tmp_path):
    p = tmp_path / "bad.csv"
    _write(p, [[10, 1, 2]], fmt="%d")
    with pytest.raises(TrainingError, match="标签"):
        load_csv(str(p))


def test_pixel_out_of_range(tmp_path):
    p = tmp_path / "bad.csv"
    _write(p, [[1, 300, 2]], fmt="%d")
    with pytest.raises(TrainingError, match="像素"):
        load_csv(str(p))


def test_ragged_and_non_numeric(tmp_path):
    p = tmp_path / "rag.csv"
    p.write_text("1,2,3\n0,4\n")
    with pytest.raises(TrainingError):
        load_csv(str(p))

    p2 = tmp_path / "txt.csv"
    p2.write_text("1,a,3\n0,4,5\n")
    with pytest.raises(TrainingError):
        load_csv(str(p2))


def test_empty_and_single_column(tmp_path):
    p = tmp_path / "one.csv"
    p.write_text("1\n2\n")
    with pytest.raises(TrainingError):
        load_csv(str(p))


# ---------------------------------------------------------------------------
# Fingerprint stability
# ---------------------------------------------------------------------------
def test_fingerprint_ignores_line_endings(tmp_path):
    rows = np.array([[1, 2, 3], [0, 4, 5]])
    p1 = tmp_path / "a.csv"
    p2 = tmp_path / "b.csv"
    np.savetxt(p1, rows, delimiter=",", fmt="%d")
    p2.write_bytes(p1.read_bytes().replace(b"\n", b"\r\n"))
    h1 = fingerprint(*load_csv(str(p1)))
    h2 = fingerprint(*load_csv(str(p2)))
    assert h1 == h2


def test_fingerprint_changes_with_value(csv_factory, tmp_path):
    p1 = csv_factory(name="x1.csv")
    labels1, pixels1 = load_csv(p1)
    h1 = fingerprint(labels1, pixels1)

    rows = np.loadtxt(p1, delimiter=",", ndmin=2)
    rows[0, 1] = (rows[0, 1] + 1) % 256
    p2 = tmp_path / "x2.csv"
    np.savetxt(p2, rows, delimiter=",", fmt="%d")
    h2 = fingerprint(*load_csv(str(p2)))
    assert h1 != h2


# ---------------------------------------------------------------------------
# Resume protection
# ---------------------------------------------------------------------------
def test_changed_csv_rejected_and_progress_kept(csv_factory, paths):
    csv1 = csv_factory(name="v1.csv", seed=1)
    data_dir = str(paths["root"] / "keep")
    _crashed_checkpoint(data_dir, csv1)

    before = Trainer(data_dir).load_checkpoint()
    saved_before = before.total_batches_saved
    assert saved_before >= 1

    csv2 = csv_factory(name="v2.csv", seed=2)  # different content
    t2 = Trainer(data_dir)
    with pytest.raises(TrainingError, match="不一致"):
        t2.start(csv2, 42, 3)

    # Original checkpoint untouched.
    after = t2.load_checkpoint()
    assert after.total_batches_saved == saved_before
    assert after.weights.tobytes() == before.weights.tobytes()
    assert after.csv_hash == before.csv_hash


def test_seed_or_epoch_change_rejected(csv_path, paths):
    data_dir = str(paths["root"] / "params")
    _crashed_checkpoint(data_dir, csv_path)

    with pytest.raises(TrainingError, match="种子和轮数"):
        Trainer(data_dir).start(csv_path, 43, 3)
    with pytest.raises(TrainingError, match="种子和轮数"):
        Trainer(data_dir).start(csv_path, 42, 4)

    # Same params still allowed to resume.
    res = Trainer(data_dir).start(csv_path, 42, 3)
    assert res["mode"] == "resume"
    Trainer(data_dir).join(timeout=60)


def test_restart_with_same_csv_resumes(csv_path, paths):
    data_dir = str(paths["root"] / "resume")
    _crashed_checkpoint(data_dir, csv_path, epochs=2)

    t2 = Trainer(data_dir)
    res2 = t2.start(csv_path, 42, 2)
    assert res2["mode"] == "resume"
    assert res2["total_batches_saved"] >= 1
    t2.join(timeout=60)
    assert t2.status()["finished"] is True


def test_finished_run_refuses_new_training(csv_path, paths):
    data_dir = str(paths["root"] / "done")
    t = Trainer(data_dir)
    t.start(csv_path, 42, 1)
    t.join(timeout=60)
    assert t.status()["finished"] is True

    with pytest.raises(TrainingError, match="已完成"):
        Trainer(data_dir).start(csv_path, 42, 1)


def test_reset_clears_progress(csv_path, paths):
    data_dir = str(paths["root"] / "reset")
    _crashed_checkpoint(data_dir, csv_path, epochs=1)
    assert Trainer(data_dir).status() is not None

    Trainer(data_dir).reset()
    assert Trainer(data_dir).status() is None

    # Fresh start possible after reset.
    t2 = Trainer(data_dir)
    res = t2.start(csv_path, 42, 1)
    assert res["mode"] == "start"
    t2.join(timeout=60)
    assert t2.status()["finished"] is True


def test_invalid_params(csv_path, paths):
    t = Trainer(str(paths["root"] / "badp"))
    with pytest.raises(TrainingError):
        t.start(csv_path, -1, 2)
    with pytest.raises(TrainingError):
        t.start(csv_path, 1, 0)
    with pytest.raises(TrainingError):
        t.start(csv_path, "x", 2)
