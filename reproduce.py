"""Reproduce the whole study from the raw data.

Usage: python reproduce.py

Runs every stage in order and writes to results/. Stops at the first failure and never
overwrites earlier results.
"""
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("Fixed data split", "pipeline.py", "partition"),
    ("Parameter selection: 90 cross-validation fits", "pipeline.py", "tune"),
    ("Pilot on validation data: 12 models", "pipeline.py", "pilot"),
    ("Single-feature experiment: plan", "single_feature_experiment.py", "plan"),
    ("Single-feature experiment: 300 models", "single_feature_experiment.py", "run"),
    ("Single-feature experiment: tables", "analyze_single_feature.py"),
    ("All-features experiment: plan", "all_features_experiment.py", "plan"),
    ("All-features experiment: 270 models", "all_features_experiment.py", "run"),
    ("All-features experiment: tables", "analyze_all_features.py"),
    ("Comparison of both experiments", "compare_designs.py"),
    ("Figures", "plot_figures.py"),
]


def check_environment() -> None:
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(f"Python 3.12 is required, found {sys.version.split()[0]}")
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, wanted = line.split("==")
            try:
                found = version(name)
            except PackageNotFoundError:
                found = "nothing"
            if found != wanted:
                raise SystemExit(f"{name} {wanted} is required, found {found}. "
                                 "Run: pip install -r requirements.txt")
    if (ROOT / "results").exists():
        raise SystemExit("results/ already exists. Move or rename it to run again.")


def main() -> None:
    check_environment()
    start = time.perf_counter()
    for i, (label, script, *arguments) in enumerate(STAGES, start=1):
        print(f"\n[{i}/{len(STAGES)}] {label}", flush=True)
        code = subprocess.run([sys.executable, str(ROOT / "src" / script), *arguments],
                              cwd=ROOT).returncode
        if code:
            raise SystemExit(f"Stopped at stage {i} ({label}), exit code {code}")
    print(f"\nAll stages completed and verified in {(time.perf_counter() - start) / 60:.1f} "
          "minutes. See results/.")


if __name__ == "__main__":
    main()
