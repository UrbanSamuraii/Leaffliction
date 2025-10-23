#!/usr/bin/env python3

# TODO: работает пока только две папки Apple и Grape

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

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt

def _setup_backend(no_show: bool) -> None:
    if no_show:
        matplotlib.use("Agg", force=True)
        return
    try:
        if "agg" in matplotlib.get_backend().lower():
            try:
                matplotlib.use("MacOSX", force=True)
            except Exception:
                matplotlib.use("TkAgg", force=True)
    except Exception:
        pass
    try:
        matplotlib.rcParams["toolbar"] = "none"
    except Exception:
        pass


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".PNG"}


def _is_image(p: Path) -> bool:
    return p.is_file() and p.suffix in IMAGE_EXTS


def _scan_one_plant_dir(plant_dir: Path) -> Tuple[str, List[str], List[int]]:
    """
    plant_dir - каталог растения, внутри которого директории классов.
    Возвращает: (plant_name, labels[], sizes[])
    """
    if not plant_dir.is_dir():
        raise ValueError(f"Not a directory: {plant_dir}")

    # Имя растения (Apple, Grape)
    plant_name = plant_dir.name

    # классы болезней
    class_dirs = [d for d in sorted(plant_dir.iterdir()) if d.is_dir()]
    if not class_dirs:
        raise ValueError(
            f"No class subdirectories in: {plant_dir} "
            "(expected e.g. apple_healthy/ ...)"
        )

    labels: List[str] = []
    sizes: List[int] = []
    for d in class_dirs:
        labels.append(d.name)
        # считаею файлы-картинки
        cnt = sum(1 for f in d.iterdir() if _is_image(f))
        sizes.append(cnt)

    return plant_name, labels, sizes


def _find_plant_dirs(root: Path) -> List[Path]:
    """
    Если на вход дали уже каталог растения (внутри сразу идут классы) — вернём его.
    Если дали общий корень, в котором находятся несколько растений — вернём их список.
    """
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")

    def looks_like_plant_dir(d: Path) -> bool:
        return any(
            dd.is_dir() and any(_is_image(f) for f in dd.iterdir())
            for dd in d.iterdir() if dd.is_dir()
        )

    if looks_like_plant_dir(root):
        return [root]

    candidates = [d for d in sorted(root.iterdir()) if d.is_dir()]
    plant_dirs = [d for d in candidates if looks_like_plant_dir(d)]

    if not plant_dirs:
        raise ValueError(
            f"No plant directories found under: {root}\n"
            "Expected something like:\n"
            "  <root>/Apple/apple_healthy/...\n"
            "  <root>/Grape/grape_* /...\n"
        )
    return plant_dirs


def _render(plant: str, labels: List[str], sizes: List[int],
            save_dir: Path | None, show: bool) -> None:
    """Рисует pie+bar в ОДНОМ окне и при --save сохраняет один PNG."""
    if not labels:
        return

    fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{plant} — class distribution", y=0.98)

    # Pie (с процентами)
    wedges, texts, autotexts = ax_pie.pie(
        sizes, labels=labels, autopct="%1.1f%%", startangle=90
    )
    ax_pie.axis('equal')  # круг

    # Bar (подписать классы по оси X)
    ax_bar.bar(labels, sizes)
    ax_bar.set_xlabel("Classes (directory names)")
    ax_bar.set_ylabel("Number of images")
    for tick in ax_bar.get_xticklabels():
        tick.set_rotation(45)
        tick.set_ha("right")

    fig.tight_layout()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / f"{plant}_distribution.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    elif show:
        plt.show()
    else:
        plt.close(fig)


def _fig_to_png_bytes(fig) -> bytes:
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    return buf.getvalue()


def distribution(root_dir: Path) -> Dict[str, Dict[str, int]]:
    """
    структура {plant: {class_label: count, ...}, ...}
    проверка на баланс
    """
    result: Dict[str, Dict[str, int]] = {}
    for plant_dir in _find_plant_dirs(root_dir):
        plant, labels, sizes = _scan_one_plant_dir(plant_dir)
        result[plant] = dict(zip(labels, sizes))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Display/save pie+bar charts of dataset distribution."
    )
    parser.add_argument("root_dir", type=Path,
                        help="Root directory (e.g. ./Apple or ./augmented_directory)")
    parser.add_argument("--save", type=Path, default=None,
                        help="Directory to save PNG charts instead of showing them")
    parser.add_argument("--no-show", action="store_true",
                        help="Do not open interactive windows (CI mode)")
    args = parser.parse_args()
    _setup_backend(args.no_show)

    try:
        dist = distribution(args.root_dir)
        if not dist:
            raise RuntimeError("Empty distribution (no images found).")

        for plant, counts in dist.items():
            labels = list(counts.keys())
            sizes = [counts[k] for k in labels]
            _render(plant, labels, sizes, args.save, not args.no_show)

        return 0
    except Exception as exc:
        print(f"[Distribution] Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
