"""Sequential R2 ClinicalBERT experiment execution."""

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PLAN = Path(
    "outputs/v214c/clinicalbert_experiment_plan.json"
)

CONFIG = Path(
    "configs/clinicalbert_r2_v214c.json"
)

ROOT = Path("outputs/v214d/runs")
LOGS = Path("logs/v214d")


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_completed(run, mode, path):

    result = json.loads(path.read_text())

    assert result["passed"]
    assert result["run"] == run
    assert result["configuration_sha256"] == sha256(CONFIG)

    if mode == "train":

        checkpoint = path.parent / "best_model"

        for name, digest in result[
            "checkpoint_hashes"
        ].items():

            assert sha256(checkpoint / name) == digest

    else:

        archive = (
            path.parent /
            "test_predictions_PRIVATE.jsonl.gz"
        )

        assert sha256(archive) == result[
            "prediction_archive_sha256"
        ]

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scope",
        choices=["pilot", "all"],
        required=True
    )

    parser.add_argument(
        "--mode",
        choices=["train", "test"],
        required=True
    )

    args = parser.parse_args()

    LOGS.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (LOGS / "clinicalbert_manager.lock").open("w")

    try:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )
    except BlockingIOError:
        raise SystemExit(
            "Another ClinicalBERT manager is running."
        )

    plan = json.loads(PLAN.read_text())

    runs = [
        row for row in plan
        if args.scope == "all" or row["pilot"]
    ]

    assert len(runs) == (
        4 if args.scope == "pilot" else 60
    )

    marker = (
        "training_complete.json"
        if args.mode == "train"
        else "test_complete.json"
    )

    completed = 0

    for index, run in enumerate(runs, start=1):

        run_id = run["run_id"]
        out = ROOT / run_id
        status = out / marker

        if status.exists():

            verify_completed(
                run, args.mode, status
            )

            completed += 1

            print(
                "SKIP VERIFIED",
                run_id,
                flush=True
            )

            continue

        logfile = LOGS / (
            run_id + "_" + args.mode + ".log"
        )

        command = [
            sys.executable,
            "scripts/26_clinicalbert_train.py",
            "--run-id", run_id,
            "--mode", args.mode
        ]

        started = time.time()

        print(
            "START",
            index,
            "/", len(runs),
            run_id,
            flush=True
        )

        with logfile.open("a") as log:

            log.write(
                "\n===== NEW EXECUTION =====\n"
            )
            log.flush()

            process = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT
            )

        if process.returncode != 0:

            raise SystemExit(
                f"FAILED {run_id}. "
                f"Inspect {logfile}"
            )

        assert status.exists()

        verify_completed(
            run, args.mode, status
        )

        completed += 1

        print(
            "COMPLETE",
            run_id,
            "seconds",
            round(time.time() - started, 2),
            flush=True
        )

    print(
        "QUEUE COMPLETE",
        completed,
        "/", len(runs),
        flush=True
    )


if __name__ == "__main__":
    main()
