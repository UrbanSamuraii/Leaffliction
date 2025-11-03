from PIL import Image
from .base import AugOp


class Flip(AugOp):
    def __init__(self):
        super().__init__("Flip")

    def apply(self, img: Image.Image) -> Image.Image:
        return img.transpose(Image.FLIP_LEFT_RIGHT)
