"""Check folders from the command line: ``python3 -m integrity --db integrity.db /path/to/videos``."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

from .scan import OK, FileChanged, classify, minute, scan_file
from .store import IntegrityStore

VIDEO = (".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".ts", ".m2ts", ".mpg", ".mpeg", ".wmv", ".flv")


def find_videos(roots: list, exclude: list) -> list:
    """List videos under ``roots``, skipping Synology metadata and any path containing an ``exclude`` text."""
    found = []
    for root in roots:
        if os.path.isfile(root):
            found.append(root)
            continue
        for folder, dirs, files in os.walk(root, onerror=lambda exc: print(f"could not list: {exc}", flush=True)):
            dirs[:] = sorted(d for d in dirs if d != "@eaDir" and not d.startswith("#"))
            for name in sorted(files):
                path = os.path.join(folder, name)
                if name.lower().endswith(VIDEO) and not name.startswith("._") and not any(x in path for x in exclude):
                    found.append(path)
    return found


def report(store: IntegrityStore, out) -> None:
    """Write every file that is not fine as CSV."""
    writer = csv.writer(out)
    writer.writerow(["state", "reason", "first", "last", "path"])
    for path, detail in store.results():
        state, reason = classify(detail)
        if state != OK:
            places = [start for start, _ in detail["runs"]] or detail["errors"]
            ends = [minute(detail, places[0]), minute(detail, places[-1])] if places else ["", ""]
            writer.writerow([state, reason] + ends + [path])


def main(argv: list | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(prog="integrity", description=__doc__)
    parser.add_argument("roots", nargs="*", help="folders or files to check")
    parser.add_argument("--db", required=True)
    parser.add_argument("--exclude", action="append", default=[], help="skip paths containing this text")
    parser.add_argument("--max-mb-s", type=float, default=0)
    parser.add_argument("--min-age", type=float, default=15, help="skip files modified in the last N minutes")
    parser.add_argument("--report", action="store_true", help="print the files that are not fine as CSV")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    store = IntegrityStore(args.db)
    if args.report:
        report(store, sys.stdout)
        return 0
    videos = find_videos(args.roots, args.exclude)
    print(f"{len(videos)} videos", flush=True)
    for number, path in enumerate(videos, 1):
        try:
            info = os.stat(path)
            if store.is_current(path, info.st_size, info.st_mtime_ns):
                continue
            if 0 <= time.time() - info.st_mtime < args.min_age * 60:
                print(f"too recent: {path}", flush=True)
                continue
            detail = scan_file(path, max_mb_s=args.max_mb_s)
        except FileChanged:
            print("changed while reading: " + path, flush=True)
            continue
        except Exception as exc:  # noqa: BLE001 - one odd file must not stop a pass that takes a day
            print(f"could not read: {path} ({exc})", flush=True)
            continue
        store.save(path, detail)
        if detail["state"] != OK or number % 50 == 0:
            speed = detail["size"] / 1e6 / max(detail["seconds"], 0.1)
            print(
                f"{number}/{len(videos)} {detail['state']} {detail['reason']} | {path} | {speed:.0f} MB/s",
                flush=True,
            )
    print(f"done {store.counts()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
