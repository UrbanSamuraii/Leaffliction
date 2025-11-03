import cv2

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter1d
from typing import Dict
from .base import TransformOp, _to_bgr


class ColorHistogram(TransformOp):
    def __init__(self, bins: int = 142) -> None:
        super().__init__("color_histogram")
        self.bins = bins

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        img_bgr = _to_bgr(img_rgb)
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        img_hls = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HLS)
        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)

        channels = {
            "red": (img_bgr, 2, 256),
            "green": (img_bgr, 1, 256),
            "blue": (img_bgr, 0, 256),
            "hue": (img_hsv, 0, 180),
            "saturation": (img_hsv, 1, 256),
            "value": (img_hsv, 2, 256),
            "lightness": (img_hls, 1, 256),
            "blue-yellow": (img_lab, 2, 256),
            "green-magenta": (img_lab, 1, 256),
        }

        hists = {
            name: cv2.calcHist(
                [img], [ch], None, [self.bins], [0, max_val]).flatten()
            for name, (img, ch, max_val) in channels.items()
        }

        total_pixels = img_rgb.shape[0] * img_rgb.shape[1]
        for k, v in hists.items():
            if v.max() > 0:
                v = (v / total_pixels) * 100
                v = gaussian_filter1d(v, sigma=1.5)
                hists[k] = v

        colors = {
            "red": "red",
            "green": "green",
            "blue": "blue",
            "hue": "purple",
            "saturation": "orange",
            "value": "brown",
            "lightness": "gray",
            "blue-yellow": "gold",
            "green-magenta": "magenta",
        }

        plt.style.use("seaborn-v0_8-darkgrid")
        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_facecolor("#EAEAF2")
        ax.set_facecolor("#EAEAF2")
        ax.grid(color="white")

        for label, hist in hists.items():
            ax.plot(hist, color=colors[label], label=label, linewidth=1.6)

        ax.set_xlabel("Pixel intensity")
        ax.set_ylabel("Proportion of pixels (%)")
        ax.set_title("Figure IV.7: Color histogram")
        ax.legend(title="color Channel", fontsize=8)
        plt.tight_layout()

        return "figure_IV_7_color_histogram", None, {}
