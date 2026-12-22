#!/usr/bin/env python3
"""Download the public DeepPCB dataset from GitHub into data/raw/DeepPCB."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEEPPCB_REPO = "https://github.com/tangsanli5201/DeepPCB.git"


def download_deeppcb(target_dir: Path, force: bool = False) -> None:
    pcb_data = target_dir / "PCBData"
    if pcb_data.exists() and not force:
        print(f"DeepPCB already present at {pcb_data}")
        return

    if target_dir.exists() and force:
        shutil.rmtree(target_dir)

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1", DEEPPCB_REPO, str(target_dir)]
    print(f"Cloning DeepPCB into {target_dir} ...")
    subprocess.run(cmd, check=True)

    trainval = pcb_data / "trainval.txt"
    test_txt = pcb_data / "test.txt"
    if not trainval.exists() or not test_txt.exists():
        raise FileNotFoundError(
            f"Expected {trainval} and {test_txt} after cloning DeepPCB."
        )
    n_trainval = len(trainval.read_text().strip().splitlines())
    n_test = len(test_txt.read_text().strip().splitlines())
    print(f"Verified DeepPCB: {n_trainval} trainval pairs, {n_test} test pairs.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download DeepPCB dataset.")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("data/raw/DeepPCB"),
        help="Destination directory for DeepPCB repository.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if directory already exists.",
    )
    args = parser.parse_args()
    download_deeppcb(args.target_dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
