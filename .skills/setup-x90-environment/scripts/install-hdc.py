#!/usr/bin/env python3
"""Install Linux x86-64 HDC and its sibling USB library from an SDK or offline zip."""
import argparse
import os
import platform
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


FILES = ("hdc", "libusb_shared.so")


def extract_pair(source, dest):
    if source.is_dir():
        candidates = [path.parent for path in source.rglob("hdc") if path.is_file()
                      and (path.parent / FILES[1]).is_file()]
        if len(candidates) != 1:
            raise ValueError("Point at one Linux SDK toolchains directory containing both files")
        for name in FILES:
            shutil.copyfile(candidates[0] / name, dest / name)
        return
    with zipfile.ZipFile(source) as archive:
        members = set(archive.namelist())
        candidates = [PurePosixPath(name).parent for name in members
                      if PurePosixPath(name).name == "hdc"
                      and str(PurePosixPath(name).with_name(FILES[1])) in members]
        if len(candidates) != 1:
            raise ValueError("Expected one HDC pair. Extract the SDK and select its Linux toolchains directory")
        for name in FILES:
            with archive.open(str(candidates[0] / name)) as src, (dest / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="SDK zip, offline zip or unpacked Linux toolchains")
    parser.add_argument("destination", type=Path, help="new installation directory")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("Use a Linux x86-64 or WSL2 x86-64 host")
    dest = args.destination.absolute()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        parser.error(f"Choose a new installation directory: {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "toolchains"
        stage.mkdir()
        extract_pair(args.source, stage)
        (stage / "hdc").chmod(0o755)
        (stage / FILES[1]).chmod(0o644)
        subprocess.run([str(stage / "hdc"), "-v"], check=True)
        os.rename(stage, dest)
    print(dest / "hdc")


if __name__ == "__main__":
    main()
