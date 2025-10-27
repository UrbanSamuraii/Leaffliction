#!/usr/bin/env python3
"""
Transformation.[ext] — Part 3 (Leaffliction)
Usage:
  # одиночное изображение → показать 6+ фигур (пример из сабжа)
  ./Transformation.py ./Apple/apple_healthy/image.JPG

  # пакетный режим: сохранить все трансформации в папку
  ./Transformation.py -src Apple/apple_healthy/ -dst dst_directory [--no-show]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
import matplotlib.pyplot as plt

from utils.config import add_common_args
from leaffliction.transform import Transformer


def _setup_backend(no_show: bool) -> None:
    try:
        if no_show:
            matplotlib.use("Agg", force=True)
        matplotlib.rcParams["toolbar"] = "none"
    except Exception:
        pass


def _parse_args(argv: List[str] | None = None):
    import argparse

    p = add_common_args(argparse.ArgumentParser(
        description="Part 3: image feature transformations (PlantCV-style)."
    ))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("image", nargs="?", type=Path,
                   help="Path to a single image (shows 6+ figures).")
    g.add_argument("-src", "--src", type=Path,
                   help="Source directory with images (batch mode).")
    p.add_argument("-dst", "--dst", type=Path,
                   help="Destination directory (required with --src).")
    return p.parse_args(argv)


def _show_grid(figures, title: str) -> None:
    import math
    n = len(figures)
    cols = 3
    rows = math.ceil(n / cols)
    plt.figure(figsize=(12, 8))  # меньше и плотнее
    for i, (suf, img) in enumerate(figures, 1):
        ax = plt.subplot(rows, cols, i)
        # suf вида figure_IV_3_mask → "Figure IV.3: Mask"
        parts = suf.replace("figure_", "").split("_", 2)
        if len(parts) >= 3 and parts[0].upper() == "IV":
            num = parts[1]
            name = parts[2].replace("_", " ").title()
            subtitle = f"Figure IV.{num}: {name}"
        else:
            subtitle = suf.replace("_", " ").title()
        ax.imshow(img)
        ax.set_title(subtitle, fontsize=10)
        ax.axis("off")
    plt.suptitle(title, y=0.98, fontsize=12)
    plt.tight_layout()
    plt.show()


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv)
    _setup_backend(args.no_show)
    tf = Transformer()

    try:
        if args.src:
            if not args.dst:
                print("[Transformation] Error: --dst is required with --src", file=sys.stderr)
                return 2
            out_dir = tf.transform_dir(args.src, args.dst)
            print(f"[Transformation] Saved transformations to: {out_dir.resolve()}")
            return 0

        # одиночное изображение: показать 6+ картинок
        outs = tf.transform_image(args.image)
        if args.no_show:
            # если запретили GUI — просто сохранить рядом с исходником
            save_dir = Path("data") / "transformed"
            save_dir.mkdir(parents=True, exist_ok=True)
            stem = args.image.stem
            for suf, img in outs:
                out_file = save_dir / f"{stem}_{suf}{args.image.suffix}"
                import cv2
                from leaffliction.transform import _to_bgr
                cv2.imwrite(str(out_file), _to_bgr(img))
            print(f"[Transformation] Saved to: {save_dir.resolve()}")
        else:
            _show_grid(outs, f"Transformations for {args.image.name}")
        return 0

    except (FileNotFoundError, NotADirectoryError, ValueError) as e:
        print(f"[Transformation] Error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"[Transformation] Unexpected error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
