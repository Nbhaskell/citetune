"""Fetch a pinned llama.cpp release into .tools/llama.cpp/ (git-ignored).

  python tools/llama_cpp.py --fetch

Two files are downloaded from the project's GitHub release and checked against the SHA-256
values pinned below: the source archive (for convert_hf_to_gguf.py and its gguf-py package) into
src/, and the Windows CPU build (for llama-quantize.exe) into bin/. Nothing is installed
system-wide. To change the build, update BUILD and both checksums.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):  # run as a script: make `tools` importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.secret_scan import verify_checksum

BUILD = "b13146"
SOURCE_URL = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{BUILD}.zip"
SOURCE_SHA256 = "bb9a2ca467d2e990d5d850d924990614d0a2d4cafcac14fc586a1f48860bbaf6"
BIN_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/"
    f"llama-{BUILD}-bin-win-cpu-x64.zip"
)
BIN_SHA256 = "8664888616ebdfbccf2c0bc0f41506631c36eaff766e220deaf40a5d8a28cdc8"
ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / ".tools" / "llama.cpp"


def extract(data: bytes, target: Path, strip_prefix: str = "") -> None:
    """Unpack a zip, dropping `strip_prefix` from each name. zipfile refuses `..` and drives."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            if not info.filename.startswith(strip_prefix) or info.is_dir():
                continue
            info.filename = info.filename[len(strip_prefix) :]
            if info.filename:
                archive.extract(info, target)


def _download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("Download URLs must be https.")
    with urllib.request.urlopen(url, timeout=300) as response:
        data: bytes = response.read()
    return data


def fetch(target: Path = TARGET) -> None:
    source = _download(SOURCE_URL)
    verify_checksum(source, SOURCE_SHA256)
    binary = _download(BIN_URL)
    verify_checksum(binary, BIN_SHA256)
    extract(source, target / "src", strip_prefix=f"llama.cpp-{BUILD}/")
    extract(binary, target / "bin")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the pinned llama.cpp release.")
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.parse_args(argv)
    fetch()
    print(f"llama.cpp {BUILD} is in {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
