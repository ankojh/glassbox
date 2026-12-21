#!/usr/bin/env python3
"""Content stamp for the frontend build in frontend/dist.

`./run.sh` and `./setup.sh` reuse `frontend/dist` only when it was built from the
current frontend sources.  Existing v1 installs have a `frontend/dist` directory
without a stamp, so the first launch rebuilds the UI instead of serving stale
assets.  Standard library only; no files outside `frontend/dist` are written.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
DEFAULT_DIST = FRONTEND / "dist"
STAMP_NAME = ".build-stamp"
STAMP_VERSION = "glassbox-frontend-build-v1"
TOP_FILES = (
    "index.html",
    "package.json",
    "package-lock.json",
    "vite.config.ts",
    "tsconfig.json",
    "tsconfig.node.json",
)
SOURCE_DIRS = ("src", "public")


def _inputs(frontend: Path) -> list[tuple[str, Path]]:
    base = frontend.resolve()
    found: dict[str, Path] = {}
    for name in TOP_FILES:
        path = frontend / name
        if path.is_file():
            found[name] = path
    for sub in SOURCE_DIRS:
        root = frontend / sub
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.name.startswith("."):
                continue
            if "__pycache__" in path.parts:
                continue
            try:
                rel = path.resolve().relative_to(base).as_posix()
            except ValueError:
                continue
            found[rel] = path
    return [(rel, found[rel]) for rel in sorted(found)]


def compute_stamp(frontend: Path = FRONTEND) -> str:
    digest = hashlib.sha256()
    digest.update((STAMP_VERSION + "\0").encode("utf-8"))
    for rel, path in _inputs(frontend):
        data = path.read_bytes()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def check(dist: Path = DEFAULT_DIST, frontend: Path = FRONTEND) -> tuple[bool, str]:
    if not dist.is_dir():
        return False, "frontend/dist is missing"
    if not (dist / "index.html").is_file():
        return False, "frontend/dist/index.html is missing"
    stamp_path = dist / STAMP_NAME
    if not stamp_path.is_file():
        return False, "frontend/dist has no build stamp (stale or v1 build)"
    try:
        saved = stamp_path.read_text(encoding="utf-8").strip()
    except OSError:
        return False, "could not read frontend build stamp"
    current = compute_stamp(frontend)
    if saved != current:
        return False, "frontend sources changed since the last UI build"
    return True, current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="exit 0 only if dist matches current frontend sources")
    group.add_argument("--write", action="store_true", help="record current source stamp in dist")
    parser.add_argument("--dist", default=str(DEFAULT_DIST), help="frontend build output directory")
    args = parser.parse_args(argv)
    dist = Path(args.dist)
    if args.check:
        ok, detail = check(dist)
        print(("ok " if ok else "stale ") + detail)
        return 0 if ok else 1
    stamp = compute_stamp()
    dist.mkdir(parents=True, exist_ok=True)
    tmp = dist / (STAMP_NAME + ".tmp")
    tmp.write_text(stamp + "\n", encoding="utf-8")
    tmp.replace(dist / STAMP_NAME)
    print(f"recorded frontend build stamp {stamp[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
