import cv2
import numpy as np

from typing import Dict, Tuple
from plantcv import plantcv as pcv

from .base import TransformOp, _ensure_uint8


class GaussianBlur(TransformOp):
    def __init__(self, ksize: Tuple[int, int] = (7, 7)) -> None:
        super().__init__("gaussian_blur")
        self.ksize = ksize

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        gray_l = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="l")

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        eq = clahe.apply(gray_l)

        blur = cv2.GaussianBlur(eq, self.ksize, 0)
        t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        soft_mask = np.clip((t - blur + 30) * 3.8, 0, 255).astype(np.uint8)
        soft_mask = cv2.GaussianBlur(soft_mask, (5, 5), 0)

        vis = cv2.cvtColor(_ensure_uint8(soft_mask), cv2.COLOR_GRAY2RGB)
        return "figure_IV_2_gaussian_blur", vis, {
            "gray_l": gray_l,
            "threshold": t,
            "blur": soft_mask
        }
