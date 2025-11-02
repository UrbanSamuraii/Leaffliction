#!/usr/bin/env python3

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
        description="display/save pie+bar charts of dataset distribution."
    ))
    p.add_argument(
        "root_dir", type=Path,
        help="Root (e.g. ./Apple, ./augmented_directory, or a common root)."
    )
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    setup_backend(args.no_show)

    # Валидация save-пути (если указан)
    save_dir = Path(args.save) if args.save else None
    if save_dir is not None and save_dir.exists() and save_dir.is_file():
        print("Error: --save points to file, must be a dir.", file=sys.stderr)
        return 2

    try:
        dist = build_distribution(args.root_dir)
        if not dist:
            print("Error: no images found.", file=sys.stderr)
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
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
