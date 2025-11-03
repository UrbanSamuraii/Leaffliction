import cv2
import numpy as np

from typing import Dict
from plantcv import plantcv as pcv
from .base import TransformOp


class AnalyzeObject(TransformOp):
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
            out = pcv.analyze.size(
                img=img_rgb, labeled_mask=filtered_mask, n_labels=2)
            if isinstance(out, np.ndarray):
                bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                mask_red = ((bgr[..., 2] > 150)
                            & (bgr[..., 1] < 80)
                            & (bgr[..., 0] < 80))
                bgr[mask_red] = (255, 0, 0)
                vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        except Exception as e:
            print("error in AnalyzeObject:", e)
            raise
        return "figure_IV_5_analyze_object", vis, {"labeled": out}
