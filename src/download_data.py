"""Automatic download and validation of the official UCI Hydraulic Systems dataset."""

from __future__ import annotations

import argparse
import logging
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from src.config import (
    RAW_DATA_DIR,
    SENSOR_NAMES,
    UCI_DATASET_URL,
    ZENODO_FALLBACK_URL,
)

logger = logging.getLogger(__name__)

EXPECTED_FILES: tuple[str, ...] = (
    *(f"{name}.txt" for name in SENSOR_NAMES),
    "profile.txt",
    "description.txt",
    "documentation.txt",
)

ARCHIVE_NAME = "condition_monitoring_of_hydraulic_systems.zip"


def verify_raw_files(raw_dir: Path = RAW_DATA_DIR) -> dict[str, object]:
    """Check whether all expected raw sensor, profile, and doc files are present."""
    raw_dir = Path(raw_dir)
    present = [name for name in EXPECTED_FILES if (raw_dir / name).is_file() and (raw_dir / name).stat().st_size > 0]
    missing = [name for name in EXPECTED_FILES if name not in present]
    return {
        "raw_dir": str(raw_dir),
        "all_present": len(missing) == 0,
        "present_count": len(present),
        "missing_files": missing,
    }


def _download_file(url: str, dest: Path, timeout: int = 180) -> None:
    """Download a file from URL to destination path using streaming writes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "HydroGuard-AI/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)


def _extract_archive(zip_path: Path, raw_dir: Path) -> None:
    """Extract zip archive and any nested data.zip into raw_dir safely."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            member_path = (raw_dir / member).resolve()
            if not str(member_path).startswith(str(raw_dir.resolve())):
                raise ValueError(f"Unsafe zip member path detected: {member}")
        zf.extractall(raw_dir)

    nested_zip = raw_dir / "data.zip"
    if nested_zip.is_file():
        with zipfile.ZipFile(nested_zip, "r") as zf:
            zf.extractall(raw_dir)
        nested_zip.unlink()


def download_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    force: bool = False,
    primary_url: str = UCI_DATASET_URL,
    fallback_url: str = ZENODO_FALLBACK_URL,
) -> Path:
    """Download and extract the official UCI Hydraulic Systems dataset.

    Tries the official UCI archive first and falls back to the Zenodo mirror if needed.
    Skips download when all expected raw files already exist unless force=True.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    status = verify_raw_files(raw_dir)
    if status["all_present"] and not force:
        logger.info("All %d dataset files already present in %s", len(EXPECTED_FILES), raw_dir)
        return raw_dir

    zip_path = raw_dir / ARCHIVE_NAME
    last_error: Exception | None = None

    for source_name, url in [("UCI", primary_url), ("Zenodo", fallback_url)]:
        try:
            logger.info("Downloading dataset from %s (%s)...", source_name, url)
            _download_file(url, zip_path)
            _extract_archive(zip_path, raw_dir)
            break
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, OSError) as exc:
            logger.warning("Download from %s failed: %s", source_name, exc)
            last_error = exc
    else:
        raise RuntimeError(
            f"Failed to download dataset from both UCI and Zenodo: {last_error}"
        ) from last_error

    final_status = verify_raw_files(raw_dir)
    if not final_status["all_present"]:
        raise FileNotFoundError(
            f"Dataset extraction incomplete; missing files: {final_status['missing_files']}"
        )

    logger.info("Dataset verified successfully in %s", raw_dir)
    return raw_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Download UCI Hydraulic Systems dataset.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Destination raw data directory")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist")
    args = parser.parse_args()

    out_dir = download_dataset(raw_dir=args.raw_dir, force=args.force)
    status = verify_raw_files(out_dir)
    print(f"Verified {status['present_count']}/{len(EXPECTED_FILES)} files in {out_dir}")


if __name__ == "__main__":
    main()
