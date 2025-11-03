import math
import random

from PIL import Image
from .base import AugOp


class Shear(AugOp):
    def __init__(self, max_ratio: float = 0.30, min_ratio: float = 0.15,
                 keep_size: bool = True, fit_mode: str = "fit", bg=None):
        super().__init__("Shear")
        self.max_ratio = max_ratio
        self.min_ratio = min_ratio
        self.keep_size = keep_size
        self.fit_mode = fit_mode
        self.bg = bg

    def _auto_bg(self, img: Image.Image):
        if self.bg is not None:
            return self.bg
        if img.mode in ("RGBA", "LA"):
            return (0, 0, 0, 0)
        if img.mode == "L":
            return 0
        return (0, 0, 0)

    @staticmethod
    def _find_perspective_coeffs(dst_pts, src_pts):
        A, B = [], []
        for (x, y), (u, v) in zip(dst_pts, src_pts):
            A.append([x, y, 1, 0, 0, 0, -x*u, -y*u])
            B.append(u)
            A.append([0, 0, 0, x, y, 1, -x*v, -y*v])
            B.append(v)
        n = 8
        M = [A[i] + [B[i]] for i in range(n)]
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
            if abs(M[pivot][col]) < 1e-12:
                raise ValueError("Perspective singular")
            M[col], M[pivot] = M[pivot], M[col]
            pv = M[col][col]
            M[col] = [m / pv for m in M[col]]
            for r in range(n):
                if r == col:
                    continue
                f = M[r][col]
                if f != 0:
                    M[r] = [M[r][c] - f * M[col][c] for c in range(n+1)]
        return tuple(M[i][-1] for i in range(n))

    @staticmethod
    def _is_convex_quad(pts):
        def cross(a, b, c):
            return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        s = [cross(pts[i], pts[(i+1) % 4], pts[(i+2) % 4]) for i in range(4)]
        return all(v > 0 for v in s) or all(v < 0 for v in s)

    # ---------- effet ----------
    def apply(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        bg = self._auto_bg(img)

        src = [(0, 0), (w, 0), (w, h), (0, h)]
        max_dx, max_dy = self.max_ratio * w, self.max_ratio * h
        min_dx, min_dy = self.min_ratio * w, self.min_ratio * h

        def sample_offset():
            def one(min_abs, max_abs):
                v = random.uniform(-max_abs, max_abs)
                if abs(v) < min_abs:
                    v = math.copysign(min_abs, v if v != 0 else 1)
                return v
            return (one(min_dx, max_dx), one(min_dy, max_dy))

        for _ in range(10):
            offs = [sample_offset() for _ in range(4)]
            dst = [
                (src[i][0] + offs[i][0], src[i][1] + offs[i][1])
                for i in range(4)]
            if self._is_convex_quad(dst):
                break
        else:
            dst = [(x, y) for (x, y) in src]

        minx = int(math.floor(min(p[0] for p in dst)))
        maxx = int(math.ceil(max(p[0] for p in dst)))
        miny = int(math.floor(min(p[1] for p in dst)))
        maxy = int(math.ceil(max(p[1] for p in dst)))
        W, H = max(maxx - minx, 1), max(maxy - miny, 1)
        dst_shifted = [(x - minx, y - miny) for (x, y) in dst]

        coeffs = self._find_perspective_coeffs(dst_shifted, src)
        warped = img.transform(
            (W, H),
            Image.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
            fillcolor=bg
        )

        if not self.keep_size:
            return warped

        if self.fit_mode == "crop":
            left = max(0, (W - w) // 2)
            top = max(0, (H - h) // 2)
            return warped.crop((left, top, left + w, top + h))

        scale = min(1.0, min(w / W, h / H))
        newW, newH = max(
            1, int(round(W * scale))), max(1, int(round(H * scale)))
        if scale < 1.0:
            warped = warped.resize(
                (newW, newH), resample=Image.Resampling.BICUBIC)
            W, H = newW, newH

        canvas = Image.new(img.mode, (w, h), bg)
        x0 = (w - W) // 2
        y0 = (h - H) // 2
        canvas.paste(warped, (x0, y0))
        return canvas
