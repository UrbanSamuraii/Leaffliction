import numpy as np
from typing import Dict
from .base import TransformOp


class SaveOriginal(TransformOp):
    def __init__(self) -> None:
        super().__init__("original")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        return "figure_IV_1_original", img_rgb.copy(), {}
