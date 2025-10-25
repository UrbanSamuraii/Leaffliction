#!/usr/bin/env python3

"""
Distribution.[extension]
Part 1 — Analysis of the Data Set (Leaffliction)

Usage:
  ./Distribution.py <root_dir> [--save <out_dir>] [--no-show]

- <root_dir>  : каталог уровня растения (напр. ./Apple) ИЛИ общий корень,
                содержащий несколько растений (./, ./srcs, ./augmented_directory).
- --save      : если указан, сохраняет графики как PNG в указанную папку.
- --no-show   : не открывать интерактивные окна (полезно в CI/автотестах).

Требования сабджекта:
- Для КАЖДОГО растения построить pie/bar c подписями от имён директорий-классов.
- Работать на любом корне датасета, в т.ч. на augmented_directory.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from utils.config import add_common_args
from utils.io import build_distribution
from utils.viz import setup_backend, render_distribution


def parse_args(argv: List[str] | None = None):
    import argparse
    p = add_common_args(argparse.ArgumentParser(
        description="Part 1: display/save pie+bar charts of dataset distribution."
    ))
    p.add_argument(
        "root_dir", type=Path,
        help="Root (e.g. ./Apple, ./Grape, ./augmented_directory, or a common root)."
    )
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    setup_backend(args.no_show)

    # Валидация save-пути (если указан)
    save_dir = Path(args.save) if args.save else None
    if save_dir is not None and save_dir.exists() and save_dir.is_file():
        print("[Distribution] Error: --save points to file, must be a directory.", file=sys.stderr)
        return 2

    try:
        dist = build_distribution(args.root_dir)
        if not dist:
            print("[Distribution] Error: empty distribution (no images found).", file=sys.stderr)
            return 3

        for plant, counts in dist.items():
            render_distribution(
                plant=plant,
                counts=counts,
                save_dir=save_dir,
                show=(not args.no_show),
            )
        return 0

    except (FileNotFoundError, NotADirectoryError, ValueError) as e:
        print(f"[Distribution] Error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"[Distribution] Unexpected error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
