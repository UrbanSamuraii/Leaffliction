import numpy as np
import albumentations as A

from PIL import Image
from .base import AugOp


class Distortion(AugOp):
    def __init__(self, mode="elastic", strength=0.35, border_mode=4):
        super().__init__("Distortion")
        assert mode in ("elastic", "grid")
        self.mode = mode
        self.strength = float(strength)
        self.border_mode = int(border_mode)

        if self.mode == "elastic":
            # Albumentations >=1.3: alpha, sigma
            alpha = 40 + 220 * self.strength   # amplitude du champ
            sigma = 6 + 10 * self.strength     # flou du champ
            self._aug = A.ElasticTransform(
                alpha=alpha,
                sigma=sigma,
                interpolation=1,   # 1 = bilinear
                border_mode=self.border_mode,
                p=1.0
            )
        else:
            distort_limit = (-0.1 * self.strength, 0.1 * self.strength)
            num_steps = max(4, int(6 + 8 * self.strength))
            self._aug = A.GridDistortion(
                num_steps=num_steps,
                distort_limit=distort_limit,
                interpolation=1,
                border_mode=self.border_mode,
                p=1.0
            )

    def apply(self, img: Image.Image) -> Image.Image:
        mode = img.mode

        if mode == "RGBA":
            rgb = np.array(img.convert("RGB"))
            a = np.array(img.getchannel("A"))
            out = self._aug(image=rgb, mask=a)
            rgb_out = out["image"]
            a_out = out["mask"]
            im = Image.fromarray(rgb_out, "RGB")
            im.putalpha(Image.fromarray(a_out))
            return im

        arr = np.array(img)
        out = self._aug(image=arr)["image"]
        return Image.fromarray(out, mode=mode)
