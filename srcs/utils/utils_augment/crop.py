from PIL import Image
from .base import AugOp, _sample_tail


class Crop(AugOp):
    def __init__(self, frac=0.85, min_crop=0.80, max_crop=0.90):
        super().__init__("Crop")
        self.min_crop, self.max_crop = min_crop, max_crop

    def apply(self, img):
        frac = 1.0 - abs(_sample_tail(1 - self.max_crop, 1 - self.min_crop))
        w, h = img.size
        nw, nh = int(w * frac), int(h * frac)
        left = (w - nw) // 2
        top = (h - nh) // 2
        return img.crop((
            left, top, left+nw, top+nh)).resize((w, h), Image.BILINEAR)
