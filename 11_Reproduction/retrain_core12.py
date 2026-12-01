"""Optional retraining entry point. Writes only to smoke_outputs; never touches formal models."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "02_Source_Code"
DATA = ROOT / "01_Raw_Data/extracted/20261124_102052_a65391"
OUT = ROOT / "11_Reproduction/smoke_outputs"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true", help="run full 750-tree reproduction")
    p.add_argument("--case-limit", type=int, default=60)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mode = "full" if args.full else "quick"
    cmd = [sys.executable, "-m", "core12.reproduce", "--mode", mode,
           "--dataset", str(DATA), "--seed", "20261126", "--n-jobs", "8",
           "--bootstrap-reps", "5000" if args.full else "100",
           "--output-root", str(OUT)]
    print("retrain command:", " ".join(str(x) for x in cmd), flush=True)
    print("NOTE: outputs are isolated under smoke_outputs and cannot overwrite archived formal models.", flush=True)
    raise SystemExit(subprocess.run(cmd, cwd=str(SRC)).returncode)


if __name__ == "__main__":
    main()
