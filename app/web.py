"""Flask training page for the handwritten-digit linear classifier."""

from __future__ import annotations

import io
import os
import tempfile

from flask import (Flask, jsonify, render_template, request, send_file)

from trainer import StaleRunError, Trainer, TrainingError

DATA_DIR = os.environ.get("TRAINER_DATA_DIR", "/data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")


def _ensure_dirs() -> None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024  # 256 MB

trainer = Trainer(DATA_DIR)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/train")
def start_training():
    upload = request.files.get("csv")
    if upload is None or upload.filename == "":
        return jsonify({"ok": False, "error": "请选择带标签的像素 CSV 文件"}), 400

    seed = request.form.get("seed", "0")
    epochs = request.form.get("epochs", "1")

    # Keep each upload in its own freshly created directory; the file is
    # untrusted input, never interpreted as code.
    _ensure_dirs()
    upload_dir = tempfile.mkdtemp(prefix="upload-", dir=UPLOAD_DIR)
    csv_path = os.path.join(upload_dir, "data.csv")
    upload.save(csv_path)

    try:
        result = trainer.start(csv_path, seed, epochs)
    except TrainingError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, **result})


@app.get("/api/status")
def get_status():
    # One consistent snapshot: progress, run state and download eligibility
    # all describe the same training, identified by ``run_id``.
    status = trainer.status()
    if status is None:
        return jsonify({"ok": True, "status": None})
    return jsonify({"ok": True, "status": status})


@app.post("/api/reset")
def reset_progress():
    try:
        trainer.reset()
    except TrainingError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True})


@app.get("/api/weights")
def download_weights():
    # ``run_id`` is the training the page is displaying. Without it the
    # download would silently hand out whatever run happens to be current.
    run_id = request.args.get("run_id")
    try:
        blob = trainer.weights_for(run_id)
    except StaleRunError as exc:
        return jsonify({"ok": False, "error": str(exc),
                        "refresh_required": True}), 409
    if blob is None:
        return jsonify({"ok": False,
                        "error": "权重尚不可下载（训练未完成）"}), 409
    return send_file(
        io.BytesIO(blob),
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name="weights.npz",
    )


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
