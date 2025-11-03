from __future__ import annotations

import random
import shutil

from pathlib import Path
from typing import List, Iterable, Tuple, Dict
from PIL import Image

from utils.config import IMAGE_EXTS
from utils.io import iter_images, write_manifest
from .utils_augment import (
    AugOp, DEFAULT_SUBJECT_OPS, _is_visibly_different,
)


class Augmentor:
    def __init__(
            self, ops: Iterable[AugOp] | None = None, seed: int | None = None):
        self.ops: List[AugOp] = list(ops) if ops else list(DEFAULT_SUBJECT_OPS)
        if seed is not None:
            random.seed(seed)

    def augment_single_image(
            self, img_path: Path, out_dir: Path | None = None) -> List[Path]:
        if not img_path.is_file():
            raise FileNotFoundError(f"Image not found: {img_path}")
        if img_path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported extension: {img_path.suffix}")
        out_dir = out_dir or img_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        img = Image.open(img_path).convert("RGB")
        outputs: List[Path] = []
        for op in self.ops:
            aug_img = None
            for _ in range(5):
                candidate = op.apply(img)
                if _is_visibly_different(img, candidate):
                    aug_img = candidate
                    break
            aug_img = aug_img or candidate
            out_name = f"{img_path.stem}_{op.name}{img_path.suffix}"
            out_path = out_dir / out_name
            aug_img.save(out_path)
            outputs.append(out_path)
        return outputs

    def balance_dataset(self, src_dir, dst_dir, split_tag="train"):
        if not src_dir.exists() or not src_dir.is_dir():
            raise NotADirectoryError(f"Not a directory: {src_dir}")

        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        def _iter_class_dirs(plant_root: Path):
            return [d for d in sorted(plant_root.iterdir()) if d.is_dir()]

        top_subdirs = [d for d in sorted(src_dir.iterdir()) if d.is_dir()]
        looks_like_classes = (
            all(any(f.is_file() for f in d.glob("*"))
                for d in top_subdirs) and
            all(d.is_dir() for d in top_subdirs))

        plant_dirs: List[Tuple[Path, Path]] = []
        if looks_like_classes:
            plant_dirs.append((src_dir, dst_dir))
        else:
            for plant in top_subdirs:
                if _iter_class_dirs(plant):
                    plant_dirs.append((plant, dst_dir / plant.name))

        manifest_rows: List[List[str]] = []

        def _next_free_path(p: Path) -> Path:
            if not p.exists():
                return p
            base = p.stem
            ext = p.suffix
            i = 1
            while True:
                cand = p.with_name(f"{base}_{i}{ext}")
                if not cand.exists():
                    return cand
                i += 1

        for plant_src, plant_dst in plant_dirs:
            plant_dst.mkdir(parents=True, exist_ok=True)

            class_dirs = _iter_class_dirs(plant_src)
            if not class_dirs:
                continue

            counts: Dict[str, int] = {
                d.name: sum(1 for _ in iter_images(d)) for d in class_dirs}
            if not counts or max(counts.values()) <= 0:
                continue
            max_count = max(counts.values())

            for class_dir in class_dirs:
                cls = class_dir.name
                dst_class = plant_dst / cls
                dst_class.mkdir(parents=True, exist_ok=True)

                images = list(iter_images(class_dir))
                for p in images:
                    out = dst_class / p.name
                    out = _next_free_path(out)
                    shutil.copy(p, out)
                    manifest_rows.append(
                        [str(out), cls, plant_src.name, split_tag, "Original"])

            ops = list(self.ops)
            m = len(ops)

            for class_dir in class_dirs:
                cls = class_dir.name
                dst_class = plant_dst / cls
                images = list(iter_images(class_dir))
                need = max_count - len(images)
                if need <= 0:
                    continue

                base = need // m
                rem = need % m
                plan_counts = [base + (1 if i < rem else 0) for i in range(m)]

                src_cycle = images.copy()
                if not src_cycle:
                    continue
                idx = 0

                for op, cnt in zip(ops, plan_counts):
                    for _ in range(cnt):
                        src_img = src_cycle[idx % len(src_cycle)]
                        idx += 1

                        orig = Image.open(src_img).convert("RGB")

                        aug = None
                        last = None
                        for _try in range(5):
                            candidate = op.apply(orig)
                            last = candidate
                            if _is_visibly_different(orig, candidate):
                                aug = candidate
                                break
                        aug = aug or last

                        out_name = (f"{Path(src_img).stem}_{op.name}"
                                    f"{Path(src_img).suffix}")
                        out_path = _next_free_path(dst_class / out_name)
                        aug.save(out_path)
                        manifest_rows.append([
                            str(out_path), cls, plant_src.name,
                            split_tag, op.name])

        manifest_csv = Path("data") / "manifest.csv"
        write_manifest(manifest_rows, manifest_csv)
        return dst_dir
