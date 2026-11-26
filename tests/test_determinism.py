"""Determinism: resumed training must equal uninterrupted training exactly.

Crash scenarios run in helper subprocesses (see crash_runner.py) because the
trainer simulates a hard process death with os._exit().
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from trainer import BATCH_SIZE, Trainer, load_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "crash_runner.py")


def _run_subprocess(data_dir, csv_path, seed, epochs, crash_point=None):
    # -I: isolated mode — no cwd, no user site, no PYTHONPATH from the
    # environment. The runner itself whitelists the trusted dependency
    # directory after startup; data directories are never on sys.path.
    cmd = [sys.executable, "-I", RUNNER, data_dir, csv_path,
           str(seed), str(epochs)]
    if crash_point:
        cmd.append(crash_point)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          timeout=120, env=env)
    return proc


def _uninterrupted(csv_path, data_dir, seed, epochs):
    proc = _run_subprocess(data_dir, csv_path, seed, epochs)
    assert proc.returncode == 0, proc.stderr
    status = json.loads(proc.stdout.strip().splitlines()[-1])
    assert status["finished"] is True
    return Trainer(data_dir).load_checkpoint().weights


def test_resume_matches_uninterrupted(csv_path, paths):
    seed, epochs = 42, 3
    labels, _ = load_csv(csv_path)
    bpe = int(np.ceil(len(labels) / BATCH_SIZE))

    ref = _uninterrupted(csv_path, str(paths["root"] / "ref"),
                         seed, epochs)

    crash_dir = str(paths["root"] / "crash")
    proc = _run_subprocess(crash_dir, csv_path, seed, epochs,
                           crash_point="after_save")
    # Hard exit code from os._exit(7).
    assert proc.returncode == 7
    first = Trainer(crash_dir).status()
    assert 1 <= first["total_batches_saved"] <= bpe
    assert first["finished"] is False

    # Restart: new process resumes from the last complete checkpoint.
    proc2 = _run_subprocess(crash_dir, csv_path, seed, epochs)
    assert proc2.returncode == 0, proc2.stderr
    status = json.loads(proc2.stdout.strip().splitlines()[-1])
    assert status["finished"] is True

    resumed = Trainer(crash_dir).load_checkpoint().weights
    np.testing.assert_array_equal(resumed, ref)
    assert resumed.tobytes() == ref.tobytes()


def test_mid_save_crash_keeps_previous_checkpoint(csv_path, paths):
    """A crash during the write leaves the previous complete checkpoint."""
    seed, epochs = 99, 2
    ref = _uninterrupted(csv_path, str(paths["root"] / "ref2"),
                         seed, epochs)

    crash_dir = str(paths["root"] / "crash2")
    # First process completes at least one full batch checkpoint.
    p1 = _run_subprocess(crash_dir, csv_path, seed, epochs,
                         crash_point="after_save")
    assert p1.returncode == 7
    t = Trainer(crash_dir)
    saved_after_first = t.status()["total_batches_saved"]

    # Second process dies *during* the next checkpoint write (tmp file left
    # behind, rename never happens).
    p2 = _run_subprocess(crash_dir, csv_path, seed, epochs,
                         crash_point="during_save")
    assert p2.returncode == 7

    t2 = Trainer(crash_dir)
    st = t2.status()
    assert st["total_batches_saved"] == saved_after_first
    # No temp files linger in a way that breaks loading.
    state = t2.load_checkpoint()
    assert state.total_batches_saved == saved_after_first

    # Final resume still reproduces the uninterrupted reference weights.
    p3 = _run_subprocess(crash_dir, csv_path, seed, epochs)
    assert p3.returncode == 0, p3.stderr
    np.testing.assert_array_equal(
        Trainer(crash_dir).load_checkpoint().weights, ref)


def test_multiple_resumptions_match(csv_path, paths):
    seed, epochs = 123, 4
    ref = _uninterrupted(csv_path, str(paths["root"] / "ref3"),
                         seed, epochs)

    crash_dir = str(paths["root"] / "crash3")
    counts = []
    for _ in range(4):
        proc = _run_subprocess(crash_dir, csv_path, seed, epochs,
                               crash_point="after_save")
        assert proc.returncode == 7
        counts.append(Trainer(crash_dir)
                      .status()["total_batches_saved"])
    assert len(set(counts)) >= 2  # progress accumulated across restarts

    proc = _run_subprocess(crash_dir, csv_path, seed, epochs)
    assert proc.returncode == 0, proc.stderr
    np.testing.assert_array_equal(
        Trainer(crash_dir).load_checkpoint().weights, ref)


def test_same_inputs_same_outputs_across_instances(csv_path, paths):
    w1 = _uninterrupted(csv_path, str(paths["root"] / "a"), 7, 2)
    w2 = _uninterrupted(csv_path, str(paths["root"] / "b"), 7, 2)
    np.testing.assert_array_equal(w1, w2)


def test_epoch_boundary_resume(csv_factory, paths):
    """Crash after exactly one epoch: epoch counter and RNG restore cleanly."""
    # n=BATCH_SIZE*2 -> exactly 2 batches per epoch, easy to reason about.
    csv_path = csv_factory(name="boundary.csv", n=BATCH_SIZE * 2,
                           pixels=12, seed=3)
    seed, epochs = 5, 2
    ref = _uninterrupted(csv_path, str(paths["root"] / "refb"),
                         seed, epochs)

    crash_dir = str(paths["root"] / "crashb")
    # Crash twice to get at/through the first-epoch boundary region.
    for _ in range(3):
        proc = _run_subprocess(crash_dir, csv_path, seed, epochs,
                               crash_point="after_save")
        assert proc.returncode == 7

    proc = _run_subprocess(crash_dir, csv_path, seed, epochs)
    assert proc.returncode == 0, proc.stderr
    np.testing.assert_array_equal(
        Trainer(crash_dir).load_checkpoint().weights, ref)
