#!/usr/bin/env python3
"""
Download the open datasets for QSR-ND (steps 1-3 of HOW_TO_RUN data setup).

Run on a machine with network access (NOT the cloud sandbox). This handles only
the OPEN datasets - it never asks for a password and never touches the
credentialed MIMIC-IV clinical tables (step 4), which require your signed Data
Use Agreement; it prints the instructions for that step instead.

    python scripts/download_data.py                 # afdb + kaggle (defaults)
    python scripts/download_data.py --datasets afdb
    python scripts/download_data.py --datasets afdb kaggle mimic-ecg
    python scripts/download_data.py --data-dir data --force

Each dataset is skipped if its target folder already looks populated, unless
--force is given, so re-running is safe.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

AFDB_DIR = "afdb"
KAGGLE_DIR = "kaggle"
MIMIC_ECG_DIR = "physionet.org"  # wget mirrors the host path under here
MIMIC_ECG_URL = "https://physionet.org/files/mimic-iv-ecg/1.0/"
KAGGLE_SLUG = "fedesoriano/stroke-prediction-dataset"


def _nonempty(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def download_afdb(data_dir: Path, force: bool) -> bool:
    """MIT-BIH Atrial Fibrillation Database - open, no login, via wfdb."""
    dest = data_dir / AFDB_DIR
    if _nonempty(dest) and not force:
        print(f"[afdb]   SKIP - {dest} already populated (use --force to redo)")
        return True
    try:
        import wfdb
    except ImportError:
        print("[afdb]   ERROR - wfdb not installed. Run: pip install -e \".[afdb]\"")
        return False
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[afdb]   downloading MIT-BIH AFDB (23 records) -> {dest} ...")
    try:
        wfdb.dl_database("afdb", str(dest))
    except Exception as e:  # noqa: BLE001 - surface any download error plainly
        print(f"[afdb]   ERROR - download failed: {e}")
        return False
    print(f"[afdb]   OK - {sum(1 for _ in dest.iterdir())} files in {dest}")
    return True


def download_kaggle(data_dir: Path, force: bool) -> bool:
    """Kaggle Stroke Prediction dataset - optional tabular risk factors."""
    dest = data_dir / KAGGLE_DIR
    if _nonempty(dest) and not force:
        print(f"[kaggle] SKIP - {dest} already populated (use --force to redo)")
        return True
    if shutil.which("kaggle") is None:
        print("[kaggle] ERROR - the `kaggle` CLI is not on PATH. Install with: pip install kaggle")
        print("[kaggle]         then put kaggle.json in ~/.kaggle/ (chmod 600 ~/.kaggle/kaggle.json).")
        return False
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[kaggle] downloading {KAGGLE_SLUG} -> {dest} ...")
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_SLUG, "-p", str(dest), "--unzip"],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"[kaggle] ERROR - kaggle CLI failed (exit {e.returncode}). "
              "Check your API token in ~/.kaggle/kaggle.json.")
        return False
    print(f"[kaggle] OK - files in {dest}")
    return True


def download_mimic_ecg(data_dir: Path, force: bool) -> bool:
    """MIMIC-IV-ECG v1.0 waveforms - open access, large (tens of GB), via wget."""
    dest = data_dir / MIMIC_ECG_DIR / "files" / "mimic-iv-ecg"
    if _nonempty(dest) and not force:
        print(f"[mimic-ecg] SKIP - {dest} already populated (use --force to redo)")
        return True
    if shutil.which("wget") is None:
        print("[mimic-ecg] ERROR - `wget` not found. macOS has curl, not wget; install with: brew install wget")
        print("[mimic-ecg]            (curl cannot recurse a PhysioNet directory tree cleanly.)")
        return False
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[mimic-ecg] downloading MIMIC-IV-ECG v1.0 (tens of GB) -> {data_dir} ...")
    print("[mimic-ecg] this is large and resumable; re-run to continue an interrupted download.")
    try:
        subprocess.run(
            ["wget", "-r", "-N", "-c", "-np", "-P", str(data_dir), MIMIC_ECG_URL],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"[mimic-ecg] ERROR - wget failed (exit {e.returncode}).")
        return False
    print(f"[mimic-ecg] OK - mirrored under {data_dir / MIMIC_ECG_DIR}")
    return True


DOWNLOADERS = {"afdb": download_afdb, "kaggle": download_kaggle, "mimic-ecg": download_mimic_ecg}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=list(DOWNLOADERS), default=["afdb", "kaggle"],
                   help="which open datasets to fetch (default: afdb kaggle)")
    p.add_argument("--data-dir", default="data", help="target directory (default: ./data)")
    p.add_argument("--force", action="store_true", help="re-download even if the target looks populated")
    args = p.parse_args()

    data_dir = Path(args.data_dir).resolve()
    print(f"Target data directory: {data_dir}\n")

    results = {name: DOWNLOADERS[name](data_dir, args.force) for name in args.datasets}

    print("\n=== summary ===")
    for name, ok in results.items():
        print(f"  {name:10s} {'OK' if ok else 'FAILED'}")

    print(
        "\nStep 4 (MIMIC-IV clinical tables) is credentialed and NOT downloaded here.\n"
        "After your PhysioNet CITI course + institutional affiliation + signed MIMIC-IV DUA\n"
        "are approved, run (it will prompt for your PhysioNet password - do not script it):\n"
        f"  wget -r -N -c -np --user <your_physionet_user> --ask-password -P {data_dir} \\\n"
        "      https://physionet.org/files/mimiciv/3.1/hosp/\n"
    )
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
