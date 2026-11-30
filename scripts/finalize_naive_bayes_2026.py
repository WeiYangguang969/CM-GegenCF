"""Run frozen NB selections once per dataset, recording an exclusive test-start marker."""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_naive_bayes_2026.py"
EXPECTED_RUNNER = "09b1528437db5834e0bd7139bc7b34d1dac117afc757b2164a05ca8096726a18"
OUTPUT = ROOT / "results" / "extension_20261124" / "naive_bayes"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=["lastfm", "gowalla", "yelp2018", "amazon-book", "ml20m"])
    args = parser.parse_args()
    if digest(RUNNER) != EXPECTED_RUNNER:
        raise ValueError("Validated runner changed; refusing final evaluation")
    for dataset in args.datasets:
        directory = OUTPUT / dataset
        files = ["predeclared_protocol.json", "validation_results.json", "BernoulliNB_selected.json", "MultinomialNB_selected.json"]
        fingerprints = {name: digest(directory / name) for name in files}
        if (directory / "summary.json").exists():
            raise FileExistsError(f"Final results already exist for {dataset}")
        command = [sys.executable, "-u", "-B", str(RUNNER), "--phase", "final", "--datasets", dataset]
        marker = {"dataset": dataset, "started_utc": datetime.now(timezone.utc).isoformat(),
                  "runner_sha256": EXPECTED_RUNNER, "frozen_selection_artifacts_sha256": fingerprints,
                  "command": command, "test_feedback_for_tuning_allowed": False}
        with (directory / "final_started.json").open("x", encoding="utf-8") as handle:
            json.dump(marker, handle, indent=2)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
