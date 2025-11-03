from __future__ import annotations

import random

from dataclasses import dataclass
from PIL import Image, ImageChops, ImageStat


def _sample_tail(min_abs: float, max_abs: float, gamma: float = 0.6) -> float:
    u = random.random()
    mag = min_abs + (max_abs - min_abs) * (u ** gamma)
    return mag if random.random() < 0.5 else -mag


def _is_visibly_different(
    orig: Image.Image,
    aug: Image.Image,
    min_area_ratio: float = 0.02,
    min_mean_diff: float = 3.0,
) -> bool:
    diff = ImageChops.difference(orig, aug).convert("L")
    bbox = diff.getbbox()
    if not bbox:
        return False
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    if area / (orig.width * orig.height) < min_area_ratio:
        return False
    mean = ImageStat.Stat(diff).mean[0]
    return mean >= min_mean_diff


@dataclass(frozen=True)
class AugOp:
    name: str

    def apply(self, img: Image.Image) -> Image.Image:
        raise NotImplementedError
