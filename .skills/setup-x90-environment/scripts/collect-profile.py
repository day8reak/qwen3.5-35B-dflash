#!/usr/bin/env python3
"""Retrieve one finished X90 graph trace and verify the raw trace and operator table."""
import argparse
import csv
import os
import re
import subprocess
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial")
    parser.add_argument("remote", help="one board profile directory after executor teardown")
    parser.add_argument("dest", type=Path, help="new local directory")
    args = parser.parse_args()
    root = PurePosixPath(args.remote)
    if not re.fullmatch(r"/data/local/tmp/([A-Za-z0-9_]+/)*[A-Za-z0-9_]+", args.remote):
        parser.error("Use a dedicated directory under /data/local/tmp with alphanumeric or underscore components")
    hdc = [os.environ.get("HDC", "hdc"), "-t", args.serial]

    def shell(command):
        return subprocess.check_output([*hdc, "shell", command], text=True).strip()

    args.dest.mkdir(parents=True, exist_ok=False)
    listing = shell(f"find {root} -type f && echo LIST_OK").splitlines()
    if not listing or listing[-1] != "LIST_OK":
        raise RuntimeError("Could not list trace directory")
    raw = []
    tables = []
    for entry in listing[:-1]:
        path = PurePosixPath(entry)
        if path.parent != root or not re.fullmatch(r"[a-zA-Z0-9_.-]+", path.name):
            raise ValueError(f"Expected one graph directory; unexpected trace path {entry!r}")
        size = int(shell(f"wc -c < {path}"))
        local = args.dest / path.name
        subprocess.run([*hdc, "file", "recv", str(path), str(local)], check=True)
        if local.stat().st_size != size:
            raise RuntimeError(f"Incomplete transfer for {local}")
        if path.suffix == ".prof" and not path.name.endswith("_client.prof") and size:
            raw.append(local)
        if path.name.endswith("_op.csv"):
            tables.append(local)
    if not raw or not tables:
        raise RuntimeError("Missing raw .prof or operator CSV; check graph completion and directory permissions")
    for table in tables:
        with table.open(encoding="utf-8-sig", newline="") as handle:
            rows = csv.reader(handle, skipinitialspace=True)
            header = [field.strip().lower() for field in next(rows)]
            duration = header.index("total time(us)")
            name = header.index("op name")
            count = 0
            for row in rows:
                if row and row[name].strip():
                    float(row[duration].strip())
                    count += 1
        if not count:
            raise ValueError(f"Empty operator table: {table}")
        print(f"{table}: {count} operator events")


if __name__ == "__main__":
    main()
