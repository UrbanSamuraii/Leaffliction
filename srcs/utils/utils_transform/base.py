from __future__ import annotations

import cv2
import numpy as np

from dataclasses import dataclass
from typing import Dict, Tuple


def _ensure_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


@dataclass(frozen=True)
class TransformOp:
    name: str

    def apply(self, img_rgb: np.ndarray,
              ctx: Dict[str, np.ndarray]
              ) -> Tuple[str, np.ndarray, Dict[str, np.ndarray]]:
        raise NotImplementedError
