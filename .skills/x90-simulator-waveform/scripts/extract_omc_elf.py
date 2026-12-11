#!/usr/bin/env python3
"""List or extract embedded KirinX90 (dav-l300) kernel ELF (.o) binaries from an .omc file."""

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys


def find_nm() -> str | None:
    for cand in (shutil.which("llvm-nm"), shutil.which("nm")):
        if cand:
            return cand
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        base = os.environ.get(env_key)
        if base:
            p = os.path.join(base, "bin", "llvm-nm")
            if os.path.isfile(p):
                return p
    return None


def scan_elfs(omc_path: str):
    data = open(omc_path, "rb").read()
    results = []
    off = 0
    seen_syms = set()
    re_sym = re.compile(rb"(te_[a-zA-Z0-9_]+__kernel\d+|[a-zA-Z0-9_]+__kernel\d+)")
    while True:
        idx = data.find(b"\x7fELF", off)
        if idx < 0:
            break
        if idx + 64 > len(data) or data[idx + 4] != 2:  # 64-bit ELF
            off = idx + 4
            continue
        e_shoff, = struct.unpack_from("<Q", data, idx + 40)
        e_shentsize, e_shnum = struct.unpack_from("<HH", data, idx + 58)
        size = e_shoff + e_shentsize * e_shnum
        if size < 64 or idx + size > len(data) or e_shentsize < 40 or e_shnum == 0 or e_shnum > 512:
            off = idx + 4
            continue
        blob = data[idx : idx + size]
        m = re_sym.search(blob)
        sym = m.group(1).decode("ascii", errors="ignore") if m else f"elf_at_0x{idx:x}"
        key = (sym, size)
        if key not in seen_syms:
            seen_syms.add(key)
            results.append((idx, size, sym, blob))
        off = idx + max(4, size)
    return results


def main():
    ap = argparse.ArgumentParser(description="List or extract embedded kernel ELFs from a KirinX90 .omc file.")
    ap.add_argument("omc", help="Path to .omc file")
    ap.add_argument("--list", action="store_true", help="List embedded kernel ELFs")
    ap.add_argument("--filter", default=None, help="Substring filter (case-insensitive) on kernel symbol name")
    ap.add_argument("--out-dir", default=None, help="Directory to write extracted .o ELF files")
    args = ap.parse_args()

    elfs = scan_elfs(args.omc)
    if args.filter:
        flt = args.filter.lower()
        elfs = [e for e in elfs if flt in e[2].lower()]

    if args.list or not args.out_dir:
        print(f"Found {len(elfs)} matching kernel ELF(s) in {args.omc}:")
        for idx, size, sym, _ in elfs:
            print(f"  offset=0x{idx:08x}  size={size:>8,} B  symbol={sym}")
        if not args.out_dir:
            return

    os.makedirs(args.out_dir, exist_ok=True)
    nm_bin = find_nm()
    for i, (idx, size, sym, blob) in enumerate(elfs):
        short = re.sub(r"[^a-zA-Z0-9_.-]+", "_", sym)[:64]
        out_path = os.path.join(args.out_dir, f"{i:02d}_{short}.o")
        with open(out_path, "wb") as f:
            f.write(blob)
        entry = sym
        if nm_bin:
            try:
                nm_out = subprocess.check_output([nm_bin, out_path], text=True, stderr=subprocess.DEVNULL)
                for line in nm_out.splitlines():
                    parts = line.split()
                    if len(parts) >= 3 and parts[2].endswith("__kernel0"):
                        entry = parts[2]
                        break
            except Exception:
                pass
        print(f"Extracted {out_path} ({size:,} B) | entry={entry}")


if __name__ == "__main__":
    main()
