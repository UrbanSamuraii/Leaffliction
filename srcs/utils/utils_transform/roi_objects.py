import cv2
import numpy as np

from typing import Dict
from .base import TransformOp, _to_bgr


class RoiObjects(TransformOp):
    def __init__(self) -> None:
        super().__init__("roi_objects")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        mask = ctx.get("mask")
        if mask is None:
            gray = cv2.cvtColor(_to_bgr(img_rgb), cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        cnts, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return "figure_IV_4_roi_objects", img_rgb, {"roi_mask": mask}

        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        vis = img_rgb.copy()
        green = np.full_like(vis, (0, 255, 0))
        vis = np.where(mask[..., None] > 0, green, vis)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 8)

        return "figure_IV_4_roi_objects", vis, {"roi_mask": mask}
