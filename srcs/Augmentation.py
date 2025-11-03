#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

from utils.config import IMAGE_EXTS


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print("Usage: ./Augmentation.py <image_or_dir>", file=sys.stderr)
        return 2

    src = Path(argv[0])

    try:
        from utils.augment import Augmentor
        aug = Augmentor()
        if src.is_file():
            if (src.suffix not in IMAGE_EXTS and
                    src.suffix.lower() not in IMAGE_EXTS):
                print(f"[Augmentation] Error: unsupported"
                      f" image extension: {src.suffix}", file=sys.stderr)
                return 2
            aug.augment_single_image(src, out_dir=Path.cwd())
            return 0

        if src.is_dir():
            aug.balance_dataset(src, Path("augmented_directory"))
            print("[Augmentation] Done.")
            return 0

        print(f"[Augmentation] Error: path not found: {src}", file=sys.stderr)
        return 2

    except KeyboardInterrupt:
        print("\n[Augmentation] Aborted by Ctrl-C", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"[Augmentation] Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
