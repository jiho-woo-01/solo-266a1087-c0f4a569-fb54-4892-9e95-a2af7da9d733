"""Deterministic softmax linear classifier training with checkpointing.

The trainer implements momentum SGD on a linear (softmax) classifier for
handwritten digits read from a labelled pixel CSV.  Every batch update is
followed by an *atomic* checkpoint write, so a process that dies while a
checkpoint is being written leaves the previous complete checkpoint intact.

Determinism contract
--------------------
For an identical CSV file, seed and number of epochs, an uninterrupted run and
a run interrupted (even repeatedly, including mid-write) and resumed produce
byte-for-byte identical final weights.  This is achieved by:

* a single, fully seeded :class:`numpy.random.Generator` whose state is
  persisted in every checkpoint;
* fixed float64 arithmetic with a fixed batch size, learning rate and
  momentum;
* resuming by replaying nothing -- the exact RNG state and momentum buffers
  are restored from the last complete checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Fixed hyper-parameters (part of the determinism contract)
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
LEARNING_RATE = 0.1
MOMENTUM = 0.9
PIXEL_SCALE = 255.0
NUM_CLASSES = 10

CHECKPOINT_NAME = "checkpoint.npz"
STATUS_NAME = "status.json"

# Crash-injection points (used by the test-suite only).
CRASH_AFTER_SAVE = "after_save"
CRASH_DURING_SAVE = "during_save"


class TrainingError(ValueError):
    """Raised for invalid user input or an incompatible resume request."""


# ---------------------------------------------------------------------------
# CSV loading / hashing
# ---------------------------------------------------------------------------
def load_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a labelled pixel CSV.

    The first column is the integer label (0..9); every remaining column is a
    pixel value (0..255).  Rows must all have the same column count.

    Returns ``(labels, pixels)`` where ``pixels`` is float64 in [0, 1].
    """
    try:
        raw = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    except OSError as exc:
        raise TrainingError(f"无法读取 CSV 文件: {exc}") from exc
    except ValueError as exc:
        raise TrainingError(
            f"CSV 解析失败（需要纯数字、逗号分隔、每行列数一致）: {exc}"
        ) from exc

    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] < 2:
        raise TrainingError("CSV 至少需要一行样本，且每行包含标签列和像素列")

    labels = raw[:, 0]
    if np.any(labels != np.round(labels)):
        raise TrainingError("标签列必须是 0-9 的整数")
    labels = labels.astype(np.int64)
    if labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise TrainingError(f"标签必须落在 0..{NUM_CLASSES - 1} 范围内")

    pixels = raw[:, 1:]
    if np.isnan(pixels).any() or np.isinf(pixels).any():
        raise TrainingError("像素数据包含 NaN 或无穷大")
    if pixels.min() < 0.0 or pixels.max() > PIXEL_SCALE:
        raise TrainingError("像素值必须落在 0..255 范围内")

    pixels = pixels / PIXEL_SCALE
    return labels, np.ascontiguousarray(pixels)


def fingerprint(labels: np.ndarray, pixels: np.ndarray) -> str:
    """Stable content fingerprint of the parsed training data.

    Hashing the parsed (canonical) arrays rather than raw text means line
    ending or whitespace differences that do not change the data do not break
    resume, while any changed value, sample or column always does.
    """
    h = hashlib.sha256()
    h.update(str(labels.shape[0]).encode())
    h.update(labels.astype(np.int64).tobytes())
    h.update(pixels.astype(np.float64).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Training state
# ---------------------------------------------------------------------------
@dataclass
class TrainState:
    """Everything needed to (re)start training deterministically."""

    csv_hash: str
    seed: int
    epochs: int
    n_samples: int
    n_features: int
    rng_state: tuple  # numpy Generator bit-generator state
    weights: np.ndarray  # shape (n_features + 1, NUM_CLASSES), last row = bias
    velocity: np.ndarray  # same shape as weights
    # Sample order of the epoch currently in progress. Persisting it means a
    # resume never re-draws the permutation, so the RNG stream (and therefore
    # every later epoch's shuffle) stays identical to an uninterrupted run.
    current_perm: Optional[np.ndarray] = None
    epoch: int = 0  # fully completed epochs
    batch: int = 0  # batches completed within the current (in-progress) epoch
    total_batches_saved: int = 0
    finished: bool = False

    @classmethod
    def initial(cls, csv_hash: str, seed: int, epochs: int,
                labels: np.ndarray, pixels: np.ndarray) -> "TrainState":
        rng = np.random.default_rng(seed)
        # Deterministic weight init drawn from the same RNG stream used for
        # shuffling, so the whole run is a function of the seed alone.
        weights = (rng.standard_normal(
            (pixels.shape[1] + 1, NUM_CLASSES), dtype=np.float64) * 0.01)
        return cls(
            csv_hash=csv_hash,
            seed=int(seed),
            epochs=int(epochs),
            n_samples=int(pixels.shape[0]),
            n_features=int(pixels.shape[1]),
            rng_state=rng.bit_generator.state,
            weights=weights,
            velocity=np.zeros_like(weights),
        )


def _softmax_cross_entropy_grad(batch_x: np.ndarray, batch_y: np.ndarray,
                                weights: np.ndarray) -> np.ndarray:
    """Mean softmax cross-entropy gradient w.r.t. the augmented weight matrix.

    ``batch_x`` is already augmented with a trailing constant-1 column.
    """
    logits = batch_x @ weights
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch_y.shape[0]), batch_y] -= 1.0
    return (batch_x.T @ probs) / batch_y.shape[0]


class Trainer:
    """Owns the training directory, its checkpoint and the worker thread."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.checkpoint_path = os.path.join(data_dir, CHECKPOINT_NAME)
        self.status_path = os.path.join(data_dir, STATUS_NAME)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[str] = None
        self._crash_point: Optional[str] = None
        # Identity of the worker run owned by *this* process. A status file
        # carrying a different id is guaranteed to be a stale leftover from a
        # process that crashed, so its "running" flag cannot be trusted.
        self._run_id: Optional[str] = None
        os.makedirs(data_dir, exist_ok=True)

    # -- checkpoint I/O ----------------------------------------------------
    def save_checkpoint(self, state: TrainState) -> None:
        """Atomically persist the checkpoint (tmp file + fsync + rename)."""
        payload = dict(
            csv_hash=state.csv_hash,
            seed=np.int64(state.seed),
            epochs=np.int64(state.epochs),
            n_samples=np.int64(state.n_samples),
            n_features=np.int64(state.n_features),
            weights=state.weights,
            velocity=state.velocity,
            current_perm=(-1 if state.current_perm is None
                          else state.current_perm),
            epoch=np.int64(state.epoch),
            batch=np.int64(state.batch),
            total_batches_saved=np.int64(state.total_batches_saved),
            finished=np.bool_(state.finished),
            rng_state=json.dumps(_jsonable(state.rng_state)),
        )
        fd, tmp_path = tempfile.mkstemp(
            prefix=".checkpoint.", suffix=".tmp", dir=self.data_dir)
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **payload)
                fh.flush()
                os.fsync(fh.fileno())
            if self._crash_point == CRASH_DURING_SAVE:
                # Simulate the process dying after the tmp file is on disk but
                # before the atomic rename.  The previous checkpoint survives.
                os._exit(7)
            os.replace(tmp_path, self.checkpoint_path)
            # Durable rename.
            dir_fd = os.open(self.data_dir, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def load_checkpoint(self) -> Optional[TrainState]:
        if not os.path.exists(self.checkpoint_path):
            return None
        try:
            with np.load(self.checkpoint_path, allow_pickle=False) as data:
                rng_state = _restore_rng_state(
                    json.loads(str(data["rng_state"])))
                state = TrainState(
                    csv_hash=str(data["csv_hash"]),
                    seed=int(data["seed"]),
                    epochs=int(data["epochs"]),
                    n_samples=int(data["n_samples"]),
                    n_features=int(data["n_features"]),
                    rng_state=rng_state,
                    weights=np.array(data["weights"], dtype=np.float64),
                    velocity=np.array(data["velocity"], dtype=np.float64),
                    current_perm=(None if int(np.asarray(
                        data["current_perm"]).flat[0]) == -1
                        else np.array(data["current_perm"], dtype=np.int64)),
                    epoch=int(data["epoch"]),
                    batch=int(data["batch"]),
                    total_batches_saved=int(data["total_batches_saved"]),
                    finished=bool(data["finished"]),
                )
        except (OSError, ValueError, KeyError, EOFError) as exc:
            # Corrupt/partial file: treat as no checkpoint rather than crash.
            raise TrainingError(
                f"检查点文件已损坏，无法恢复: {exc}") from exc
        return state

    def _write_status(self, state: TrainState, running: bool,
                      error: Optional[str]) -> None:
        status = {
            "run_id": self._run_id,
            "running": running,
            "finished": state.finished,
            "error": error,
            "csv_hash": state.csv_hash,
            "seed": state.seed,
            "epochs": state.epochs,
            "epoch": state.epoch,
            "batch_in_epoch": state.batch,
            "batches_per_epoch": int(
                np.ceil(state.n_samples / BATCH_SIZE)),
            "total_batches_saved": state.total_batches_saved,
            "n_samples": state.n_samples,
            "n_features": state.n_features,
            "has_weights": state.finished,
        }
        fd, tmp_path = tempfile.mkstemp(
            prefix=".status.", suffix=".tmp", dir=self.data_dir)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(status, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.status_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    # -- public control ----------------------------------------------------
    def start(self, csv_path: str, seed: int, epochs: int,
              crash_point: Optional[str] = None) -> dict:
        """Validate input and (re)start training in a background thread."""
        try:
            seed = int(seed)
            epochs = int(epochs)
        except (TypeError, ValueError) as exc:
            raise TrainingError("种子和轮数必须是整数") from exc
        if seed < 0:
            raise TrainingError("随机种子必须是非负整数")
        if epochs <= 0:
            raise TrainingError("训练轮数必须是正整数")

        labels, pixels = load_csv(csv_path)
        data_hash = fingerprint(labels, pixels)

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise TrainingError("训练正在进行中，请等待结束后再操作")

            existing = self.load_checkpoint()
            if existing is not None:
                if existing.finished:
                    raise TrainingError(
                        "训练已完成。如需重新训练，请先重置当前进度。")
                if existing.csv_hash != data_hash:
                    # Refuse resume but keep the original progress untouched.
                    raise TrainingError(
                        "CSV 内容与已有检查点不一致，已拒绝续训并保留原进度。"
                        "如确需重新训练，请先重置当前进度。")
                if existing.seed != seed or existing.epochs != epochs:
                    raise TrainingError(
                        "续训时种子和轮数必须与原训练一致，已保留原进度。")
                if (existing.n_samples != pixels.shape[0]
                        or existing.n_features != pixels.shape[1]):
                    raise TrainingError(
                        "CSV 维度与已有检查点不一致，已拒绝续训并保留原进度。")
                state = existing
                mode = "resume"
            else:
                state = TrainState.initial(data_hash, seed, epochs,
                                           labels, pixels)
                self.save_checkpoint(state)
                mode = "start"

            self._error = None
            self._crash_point = crash_point
            self._run_id = uuid.uuid4().hex
            self._write_status(state, running=True, error=None)
            self._thread = threading.Thread(
                target=self._run,
                args=(labels, pixels, state),
                name="trainer",
                daemon=True,
            )
            self._thread.start()

        return {"mode": mode, "total_batches_saved":
                state.total_batches_saved}

    def reset(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise TrainingError("训练正在进行中，无法重置")
            for path in (self.checkpoint_path, self.status_path):
                if os.path.exists(path):
                    os.unlink(path)
            self._error = None
            self._run_id = None

    def status(self) -> Optional[dict]:
        """Return current status, derived from checkpoint + thread state."""
        data = None
        if os.path.exists(self.status_path):
            try:
                with open(self.status_path) as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                data = None

        state = self.load_checkpoint()
        if state is None:
            return None

        with self._lock:
            alive = (self._thread is not None
                     and self._thread.is_alive())
            error = self._error

        # The status file may claim "running" while no worker exists in this
        # process (e.g. after a hard crash and restart). A run_id mismatch
        # proves the file is a stale leftover from a dead process.
        file_claims_running = bool(data and data.get("running"))
        same_run = bool(data and data.get("run_id") == self._run_id)
        if file_claims_running and not (alive and same_run):
            running = False
        else:
            running = alive

        result = {
            "running": running,
            "finished": state.finished,
            "error": error,
            "csv_hash": state.csv_hash,
            "seed": state.seed,
            "epochs": state.epochs,
            "epoch": state.epoch,
            "batch_in_epoch": state.batch,
            "batches_per_epoch": int(np.ceil(state.n_samples / BATCH_SIZE)),
            "total_batches_saved": state.total_batches_saved,
            "n_samples": state.n_samples,
            "n_features": state.n_features,
            "has_weights": state.finished,
        }
        return result

    def weights_bytes(self) -> Optional[bytes]:
        """Serialize final weights/biases for download."""
        state = self.load_checkpoint()
        if state is None or not state.finished:
            return None
        import io
        buf = io.BytesIO()
        # Last row of the augmented matrix is the bias.
        np.savez(buf, weights=state.weights[:-1, :],
                 bias=state.weights[-1, :], seed=np.int64(state.seed),
                 epochs=np.int64(state.epochs), csv_hash=state.csv_hash)
        return buf.getvalue()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # -- training loop -----------------------------------------------------
    def _run(self, labels: np.ndarray, pixels: np.ndarray,
             state: TrainState) -> None:
        try:
            rng = np.random.default_rng()
            rng.bit_generator.state = state.rng_state
            n = pixels.shape[0]
            ones = np.ones((pixels.shape[0], 1), dtype=np.float64)
            augmented = np.concatenate([pixels, ones], axis=1)
            batches_per_epoch = int(np.ceil(n / BATCH_SIZE))

            while state.epoch < state.epochs:
                if state.current_perm is None:
                    # Fresh epoch: draw (and immediately persist) the order.
                    perm = rng.permutation(n)
                    state.current_perm = perm
                    state.batch = 0
                    state.rng_state = rng.bit_generator.state
                    self.save_checkpoint(state)
                else:
                    # Mid-epoch resume: reuse the exact order drawn before the
                    # crash. No RNG draw happens here, so the stream stays in
                    # lock-step with an uninterrupted run.
                    perm = state.current_perm

                shuffled_x = augmented[perm]
                shuffled_y = labels[perm]

                # Resume inside an epoch: skip already-completed batches.
                start_batch = state.batch
                for b in range(start_batch, batches_per_epoch):
                    lo = b * BATCH_SIZE
                    hi = min(lo + BATCH_SIZE, n)
                    grad = _softmax_cross_entropy_grad(
                        shuffled_x[lo:hi], shuffled_y[lo:hi], state.weights)
                    state.velocity = (
                        MOMENTUM * state.velocity
                        - LEARNING_RATE * grad)
                    state.weights = state.weights + state.velocity
                    state.batch = b + 1
                    state.total_batches_saved += 1
                    state.rng_state = rng.bit_generator.state
                    self.save_checkpoint(state)
                    if state.total_batches_saved % 5 == 0:
                        self._write_status(
                            state, running=True, error=None)
                    if self._crash_point == CRASH_AFTER_SAVE:
                        os._exit(7)

                state.epoch += 1
                state.batch = 0
                # Drop the finished epoch's order before the next draw.
                state.current_perm = None
                state.rng_state = rng.bit_generator.state
                self.save_checkpoint(state)
                self._write_status(state, running=True, error=None)

            state.finished = True
            state.rng_state = rng.bit_generator.state
            self.save_checkpoint(state)
            self._write_status(state, running=False, error=None)
        except Exception as exc:  # noqa: BLE001 - surfaced via status
            with self._lock:
                self._error = str(exc)
            try:
                self._write_status(state, running=False, error=str(exc))
            except OSError:
                pass


# ---------------------------------------------------------------------------
# JSON helpers for numpy RNG state (contains tuples and numpy scalars)
# ---------------------------------------------------------------------------
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": True,
                "data": obj.tolist(),
                "dtype": str(obj.dtype)}
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _dejsonable(obj):
    if isinstance(obj, dict):
        if obj.get("__ndarray__"):
            return np.array(obj["data"], dtype=np.dtype(obj["dtype"]))
        return {k: _dejsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_dejsonable(v) for v in obj]
    return obj


def _restore_rng_state(obj) -> dict:
    """Rebuild a numpy bit-generator state dict from JSON data.

    JSON turns tuples into lists; numpy requires the inner ``state`` entry
    to keep its original type (scalar int for PCG64, tuple for Philox/SFC64)
    and the surrounding fields to be plain Python ints.
    """
    restored = _dejsonable(obj)
    bit = restored["state"]
    if isinstance(bit["state"], list):
        bit["state"] = tuple(int(x) for x in bit["state"])
    else:
        bit["state"] = int(bit["state"])
    bit["inc"] = int(bit["inc"])
    restored["has_uint32"] = int(restored["has_uint32"])
    restored["uinteger"] = int(restored["uinteger"])
    return restored
