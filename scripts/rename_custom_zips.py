"""Rename custom clip ZIP archives to sequential names.

The first ZIP in lexicographic order becomes custom_clip_01.zip, the second
custom_clip_02.zip, and so on. Use --dry-run to preview before renaming.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rename custom ZIP clips in sequence.")
    parser.add_argument("--zip-dir", type=Path, default=Path("data/custom/zips"), help="Directory containing ZIP files.")
    parser.add_argument("--prefix", default="custom_clip_", help="Prefix for renamed archives.")
    parser.add_argument("--start", type=int, default=1, help="Starting index for numbering.")
    parser.add_argument("--dry-run", action="store_true", help="Preview renames without applying them.")
    return parser.parse_args()


def rename_archives(zip_dir: Path, prefix: str, start: int, dry_run: bool) -> None:
    archives = sorted(p for p in zip_dir.glob("*.zip") if p.is_file())
    if not archives:
        print("No ZIP files found in", zip_dir)
        return

    planned = []
    for idx, archive in enumerate(archives, start=start):
        new_name = f"{prefix}{idx:02d}.zip"
        target = archive.with_name(new_name)
        planned.append((archive, target))

    print("Planned renames:")
    for src, dst in planned:
        print(f"  {src.name} -> {dst.name}")

    if dry_run:
        print("Dry run: no files renamed.")
        return

    for _, dst in planned:
        if dst.exists():
            raise FileExistsError(f"Target {dst} already exists.")

    for src, dst in planned:
        src.rename(dst)
    print("Renaming complete.")


def main() -> None:
    args = parse_args()
    rename_archives(args.zip_dir, args.prefix, args.start, args.dry_run)


if __name__ == "__main__":
    main()
