"""Download utilities for PTB-XL v1.0.3 (100 Hz + metadata) and PTB-XL+ v1.0.1 features."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm

from src.config import PTBXL_DIR, PTBXL_PLUS_DIR

PTBXL_ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)
PTBXL_PLUS_BASE_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1"
PTBXL_PLUS_FEATURE_FILES = [
    "features/unig_features.csv",
    "features/12sl_features.csv",
]


def _download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Stream-download a URL to dest with a progress bar, resuming if partial exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    headers = {}
    existing_size = tmp_path.stat().st_size if tmp_path.exists() else 0
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    with requests.get(url, stream=True, headers=headers, timeout=60) as r:
        if r.status_code == 416:
            # Already fully downloaded
            tmp_path.rename(dest)
            return dest
        r.raise_for_status()

        mode = "ab" if r.status_code == 206 else "wb"
        if mode == "wb":
            existing_size = 0
        total = int(r.headers.get("content-length", 0)) + existing_size

        with (
            open(tmp_path, mode) as f,
            tqdm(
                total=total if total > 0 else None,
                initial=existing_size,
                unit="B",
                unit_scale=True,
                desc=dest.name,
            ) as pbar,
        ):
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    tmp_path.rename(dest)
    return dest


def download_ptbxl(dest_dir: Path = PTBXL_DIR, keep_zip: bool = False) -> Path:
    """Download PTB-XL v1.0.3 and extract metadata + 100 Hz records only."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    db_csv = dest_dir / "ptbxl_database.csv"
    scp_csv = dest_dir / "scp_statements.csv"
    records100_dir = dest_dir / "records100"

    if db_csv.exists() and scp_csv.exists() and records100_dir.exists():
        n_hea = sum(1 for _ in records100_dir.rglob("*.hea"))
        if n_hea >= 21000:
            print(f"[PTB-XL] Already present at {dest_dir} ({n_hea} 100 Hz records).")
            return dest_dir

    zip_path = dest_dir / "ptb-xl-1.0.3.zip"
    if not zip_path.exists():
        print(f"[PTB-XL] Downloading v1.0.3 archive from PhysioNet to {zip_path}...")
        _download_file(PTBXL_ZIP_URL, zip_path)

    print("[PTB-XL] Extracting metadata and records100/ (skipping 500 Hz signals)...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        # Strip top-level folder prefix inside the zip
        keep_members = []
        for m in members:
            parts = Path(m).parts
            if len(parts) < 2:
                continue
            rel = Path(*parts[1:])
            rel_str = rel.as_posix()
            if (
                rel_str in {"ptbxl_database.csv", "scp_statements.csv"}
                or rel_str.startswith("records100/")
            ) and not m.endswith("/"):
                keep_members.append((m, dest_dir / rel))

        for m, target in tqdm(keep_members, desc="Extracting PTB-XL 100Hz"):
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                dst.write(src.read())

    if not keep_zip and zip_path.exists():
        zip_path.unlink()

    print(f"[PTB-XL] Ready at {dest_dir}.")
    return dest_dir


def download_ptbxl_plus(
    dest_dir: Path = PTBXL_PLUS_DIR,
    files: Iterable[str] = PTBXL_PLUS_FEATURE_FILES,
) -> Path:
    """Download PTB-XL+ v1.0.1 tabular ECG feature CSVs from PhysioNet."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_path in files:
        target = dest_dir / rel_path
        if target.exists() and target.stat().st_size > 100_000:
            print(f"[PTB-XL+] Already present: {target}")
            continue
        url = f"{PTBXL_PLUS_BASE_URL}/{rel_path}"
        print(f"[PTB-XL+] Downloading {url}...")
        _download_file(url, target)
    return dest_dir
