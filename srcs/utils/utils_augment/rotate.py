from PIL import Image
from .base import AugOp, _sample_tail


class Rotate(AugOp):
    def __init__(self, max_deg: int = 15, min_abs: int = 5):
        super().__init__("Rotate")
        self.max_deg = max_deg
        self.min_abs = min_abs

    def apply(self, img: Image.Image) -> Image.Image:
        angle = _sample_tail(self.min_abs, self.max_deg)
        return img.rotate(angle, resample=Image.BICUBIC, expand=True)
