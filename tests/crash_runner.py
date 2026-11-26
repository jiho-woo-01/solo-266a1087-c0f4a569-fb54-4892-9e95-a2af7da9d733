"""Helper for crash tests: run a Trainer in a *separate* process.

Invoked by tests so os._exit() inside the trainer thread kills this helper
process instead of the pytest runner.

Usage:
    python crash_runner.py <data_dir> <csv_path> <seed> <epochs> [crash_point]

Prints the final status JSON on a single line when the run finishes normally.
"""

from __future__ import annotations

import json
import os
import sys

# Running under python -I (isolated): make trusted third-party packages
# importable without ever putting data/cwd directories on sys.path.
import site  # noqa: E402

_user_site = site.getusersitepackages()
if os.path.isdir(_user_site) and _user_site not in sys.path:
    sys.path.append(_user_site)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "app"))

from trainer import Trainer  # noqa: E402


def main() -> None:
    data_dir, csv_path = sys.argv[1], sys.argv[2]
    seed, epochs = int(sys.argv[3]), int(sys.argv[4])
    crash_point = sys.argv[5] if len(sys.argv) > 5 else None

    trainer = Trainer(data_dir)
    trainer.start(csv_path, seed, epochs, crash_point=crash_point)
    trainer.join(timeout=300)
    print(json.dumps(trainer.status()))


if __name__ == "__main__":
    main()
