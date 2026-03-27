from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path
import requests


def has_any_csv(path: str | Path) -> bool:
    path = Path(path)
    return any(path.rglob("*.csv"))


def download_uci_dataset(zip_url: str, raw_dir: str | Path, timeout: int = 60) -> Path:
    """Download and extract the official UCI Beijing Multi-Site Air Quality dataset."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if any((raw_dir).glob("*.csv")):
        return raw_dir

    response = requests.get(zip_url, timeout=timeout)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(raw_dir)

    return raw_dir


def copy_sample_dataset(sample_dir: str | Path, raw_dir: str | Path) -> Path:
    """Copy the bundled sample dataset into the working raw data directory."""
    sample_dir = Path(sample_dir)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not sample_dir.exists():
        raise FileNotFoundError(f"Sample data directory not found: {sample_dir}")

    for csv_path in sample_dir.rglob("*.csv"):
        dest = raw_dir / csv_path.name
        shutil.copy2(csv_path, dest)
    return raw_dir
