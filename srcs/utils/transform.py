from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple, Dict
import cv2
import numpy as np

from utils.config import IMAGE_EXTS
from utils.io import iter_images
from .utils_transform import (
    TransformOp, DEFAULT_TRANSFORMS, _ensure_uint8, _to_bgr, ColorHistogram,
)


class Transformer:
    def __init__(self, ops: Iterable[TransformOp] | None = None) -> None:
        self.ops: List[TransformOp] = (
            list(ops) if ops else list(DEFAULT_TRANSFORMS))

    def _safe_run(self, img_rgb: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        outputs: List[Tuple[str, np.ndarray]] = []
        ctx: Dict[str, np.ndarray] = {}
        for op in self.ops:
            try:
                suf, out_img, new_ctx = op.apply(img_rgb, ctx)
                if out_img is not None:
                    outputs.append((suf, _ensure_uint8(out_img)))
                if new_ctx:
                    ctx.update(new_ctx)
            except Exception as e:
                fallback = img_rgb.copy()
                cv2.putText(
                    fallback,
                    f"{op.name} failed: {type(e).__name__}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1,
                )
                outputs.append((f"{op.name}_error", fallback))
        return outputs

    def transform_image(
            self, img_path: Path, is_dir: bool = False
            ) -> List[Tuple[str, np.ndarray]]:
        if not img_path.is_file():
            raise FileNotFoundError(f"Image not found: {img_path}")
        if img_path.suffix.lower() not in {e.lower() for e in IMAGE_EXTS}:
            raise ValueError(f"Unsupported extension: {img_path.suffix}")

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not is_dir:
            self.ops.append(ColorHistogram())
        return self._safe_run(img)

    def transform_dir(self, src_dir: Path, dst_dir: Path) -> Path:
        if not src_dir.exists() or not src_dir.is_dir():
            raise NotADirectoryError(f"Not a directory: {src_dir}")
        dst_dir.mkdir(parents=True, exist_ok=True)

        for img_path in iter_images(src_dir):
            outs = self.transform_image(img_path, True)
            stem = img_path.stem
            for suf, out in outs:
                out_name = f"{stem}_{suf}{img_path.suffix}"
                out_file = dst_dir / out_name
                cv2.imwrite(str(out_file), _to_bgr(out))
        return dst_dir
