import cv2
import numpy as np

from typing import Dict
from plantcv import plantcv as pcv
from .base import TransformOp


class BinaryMask(TransformOp):
    def __init__(self, threshold: int = 0, preview: str = "natural"):
        super().__init__("mask")
        self.threshold = int(threshold)
        self.preview = preview

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        H, W = img_rgb.shape[:2]

        L = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="l").astype(np.uint8)
        A = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="a").astype(np.uint8)

        m_leaf = pcv.threshold.otsu(gray_img=L, object_type="dark")

        m = max(2, int(0.05 * min(H, W)))
        border = np.zeros((H, W), np.uint8)
        border[:m, :] = 255
        border[-m:, :] = 255
        border[:, :m] = 255
        border[:, -m:] = 255
        bg_mask = (border > 0) & (m_leaf == 0)
        bgA = float(A[bg_mask].mean()) if bg_mask.any() else float(A.mean())

        GREEN_DELTA = 6.0
        BROWN_TOLERANCE = 12.0

        leaf_like = (
            (A.astype(np.float32) < bgA - GREEN_DELTA) |
            ((A.astype(np.float32) < bgA + BROWN_TOLERANCE) & (L < 100))
        ).astype(np.uint8) * 255

        leaf_mask = cv2.bitwise_and(m_leaf, leaf_like)

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        leaf_mask = cv2.morphologyEx(
            leaf_mask, cv2.MORPH_OPEN,  k3, iterations=1)
        leaf_mask = cv2.morphologyEx(
            leaf_mask, cv2.MORPH_CLOSE, k5, iterations=1)

        white_ratio = float((leaf_mask > 0).sum()) / leaf_mask.size
        if white_ratio > 0.85:
            leaf_mask = cv2.bitwise_not(leaf_mask)

        if self.preview == "binary":
            vis = np.zeros_like(img_rgb)
            vis[leaf_mask > 0] = (255, 255, 255)
        else:
            masked = pcv.apply_mask(
                img=img_rgb, mask=leaf_mask, mask_color="white")
            vis = masked

        return "figure_IV_3_mask", vis, {
            "mask": leaf_mask,
            "bg_A": bgA,
            "L": L,
        }
