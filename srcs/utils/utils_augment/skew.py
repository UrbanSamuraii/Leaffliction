import math
from PIL import Image
from .base import AugOp, _sample_tail


class Skew(AugOp):
    def __init__(self, max_deg=20.0, min_abs=5.0,
                 direction="x", keep_size=True, bg=None):
        super().__init__("Skew")
        self.max_deg = max_deg
        self.min_abs = min_abs
        self.direction = direction
        self.keep_size = keep_size
        self.bg = bg

    def _auto_bg(self, img: Image.Image):
        if self.bg is not None:
            return self.bg
        if img.mode in ("RGBA", "LA"):
            return (0, 0, 0, 0)
        if img.mode == "L":
            return 0
        return (0, 0, 0)

    def apply(self, img: Image.Image) -> Image.Image:
        angle = _sample_tail(self.min_abs, self.max_deg)
        k = math.tan(math.radians(angle))
        w, h = img.size
        bg = self._auto_bg(img)

        if self.direction == "x":
            W = int(math.ceil(w + abs(k) * h))
            H = h
            left_offset = int(math.floor(min(0.0, k * h)))
            data = (1.0, -k, float(left_offset), 0.0, 1.0, 0.0)
        else:
            W = w
            H = int(math.ceil(h + abs(k) * w))
            top_offset = int(math.floor(min(0.0, k * w)))
            data = (1.0, 0.0, 0.0, -k, 1.0, float(top_offset))

        big = img.transform(
            (W, H),
            Image.AFFINE,
            data,
            resample=Image.Resampling.BICUBIC,
            fillcolor=bg
        )

        if not self.keep_size:
            return big

        canvas = Image.new(img.mode, (w, h), bg)
        scale = min(w / W, h / H, 1.0)
        newW, newH = max(
            1, int(round(W * scale))), max(1, int(round(H * scale)))
        if scale < 1.0:
            big = big.resize((newW, newH), Image.Resampling.BICUBIC)
        x0 = (w - big.width) // 2
        y0 = (h - big.height) // 2
        canvas.paste(big, (x0, y0))
        return canvas
