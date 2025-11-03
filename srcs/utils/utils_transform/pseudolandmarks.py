import cv2
import numpy as np

from typing import Dict
from plantcv import plantcv as pcv
from .base import TransformOp


class Pseudolandmarks(TransformOp):
    def __init__(self) -> None:
        super().__init__("analyze_object")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        try:
            roi = pcv.roi.rectangle(img=img_rgb, x=128, y=128, h=128, w=128)
            a_gray = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="a")
            bin_mask = pcv.threshold.otsu(gray_img=a_gray, object_type="dark")
            cleaned_mask = pcv.fill(bin_img=bin_mask, size=50)
            filtered_mask = pcv.roi.filter(
                mask=cleaned_mask, roi=roi, roi_type="partial")
            top, bottom, center_v = pcv.homology.x_axis_pseudolandmarks(
                img=img_rgb, mask=filtered_mask)
            out = img_rgb.copy()

            colors = [(0, 0, 255), (255, 0, 255), (255, 80, 0)]
            for pts, color in zip([top, bottom, center_v], colors):
                if not isinstance(pts, np.ndarray):
                    continue
                if pts.size == 0:
                    continue
                pts = np.asarray(pts)
                if pts.ndim > 1:
                    pts = pts.reshape(-1, 2)
                for (x, y) in pts:
                    cv2.circle(
                        out,
                        (int(x), int(y)),
                        radius=4,
                        color=color,
                        thickness=-1
                        )

        except Exception as e:
            print("error in Pseudolandmarks:", e)
            raise
        return "figure_IV_6_pseudolandmarks", out, {"labeled": out}
