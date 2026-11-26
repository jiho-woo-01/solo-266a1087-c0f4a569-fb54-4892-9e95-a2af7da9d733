"""Shared pytest fixtures: isolated data/upload dirs and a synthetic CSV."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from trainer import BATCH_SIZE, Trainer, load_csv, fingerprint  # noqa: E402


@pytest.fixture
def paths(tmp_path):
    data_dir = tmp_path / "data"
    upload_dir = tmp_path / "uploads"
    data_dir.mkdir()
    upload_dir.mkdir()
    return {"data": str(data_dir), "uploads": str(upload_dir),
            "root": tmp_path}


@pytest.fixture
def csv_factory(tmp_path):
    def _make(name="train.csv", n=120, pixels=20, seed=7):
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, 10, size=n)
        base = labels[:, None] * 6 + rng.normal(0, 20, size=(n, pixels))
        pix = np.clip(120 + base, 0, 255).round().astype(np.int64)
        table = np.column_stack([labels, pix])
        path = tmp_path / name
        np.savetxt(path, table, delimiter=",", fmt="%d")
        return str(path)
    return _make


@pytest.fixture
def csv_path(csv_factory):
    return csv_factory()


@pytest.fixture
def labels_pixels(csv_path):
    return load_csv(csv_path)


@pytest.fixture
def csv_hash(labels_pixels):
    labels, pixels = labels_pixels
    return fingerprint(labels, pixels)


def batches_per_epoch(n: int) -> int:
    return int(np.ceil(n / BATCH_SIZE))
