#!/usr/bin/env python3
"""Run all PSST verification and benchmark demonstration scripts sequentially."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
DEMOS = [
    "01_verify_reynolds_projectors.py",
    "02_predict_2d_perovskites.py",
    "03_analyze_chiral_bilayers.py",
    "04_verify_cross_symmetry.py",
]


def main() -> None:
    for script in DEMOS:
        path = SCRIPTS_DIR / script
        print(f"\n>>> Running {script} ...", flush=True)
        subprocess.run([sys.executable, str(path)], check=True)
    print("\n" + "=" * 78)
    print("ALL PSST VERIFICATION SCRIPTS PASSED SUCCESSFULLY.")
    print("=" * 78)


if __name__ == "__main__":
    main()
