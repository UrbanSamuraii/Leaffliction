from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Iterable, Sequence, Tuple, Dict
from PIL import Image, ImageChops, ImageStat, ImageFilter, ImageEnhance
import random
import shutil
import math
import numpy as np
import albumentations as A

from utils.config import IMAGE_EXTS
from utils.io import iter_images, write_manifest

def _sample_tail(min_abs: float, max_abs: float, gamma: float = 0.6) -> float:
    """
    Сэмплирование величины из хвостов: чем меньше gamma (<1), тем чаще крупные значения.
    Возвращает signed величину (±).
    """
    u = random.random()
    mag = min_abs + (max_abs - min_abs) * (u ** gamma)
    return mag if random.random() < 0.5 else -mag

def _is_visibly_different(orig: Image.Image, aug: Image.Image,
                          min_area_ratio: float = 0.02,
                          min_mean_diff: float = 3.0) -> bool:
    diff = ImageChops.difference(orig, aug).convert("L")
    bbox = diff.getbbox()
    if not bbox:
        return False
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    if area / (orig.width * orig.height) < min_area_ratio:
        return False
    mean = ImageStat.Stat(diff).mean[0]
    return mean >= min_mean_diff


@dataclass(frozen=True)
class AugOp:
    name: str

    def apply(self, img: Image.Image) -> Image.Image:
        raise NotImplementedError


class Flip(AugOp):
    def __init__(self):
        super().__init__("Flip")
    def apply(self, img: Image.Image) -> Image.Image:
        return img.transpose(Image.FLIP_LEFT_RIGHT)

class Rotate(AugOp):
    def __init__(self, max_deg: int = 15, min_abs: int = 5):
        super().__init__("Rotate")
        self.max_deg = max_deg
        self.min_abs = min_abs
    def apply(self, img: Image.Image) -> Image.Image:
        angle = _sample_tail(self.min_abs, self.max_deg)
        return img.rotate(angle, resample=Image.BICUBIC, expand=True)

class Shear(AugOp):
    """
    Déformation projective 'chaotique' (jitter par coin).
    - max_ratio / min_ratio : amplitude des offsets de coins (en % de w/h)
    - keep_size : si True, sortie aux dimensions d'origine
    - fit_mode : "fit" (letterbox, pas de coupe) | "crop" (recadrage central)
    """
    def __init__(self, max_ratio: float = 0.30, min_ratio: float = 0.15,
                 keep_size: bool = True, fit_mode: str = "fit", bg=None):
        super().__init__("Shear")
        self.max_ratio = max_ratio
        self.min_ratio = min_ratio
        self.keep_size = keep_size
        self.fit_mode = fit_mode  # "fit" ou "crop"
        self.bg = bg

    # ---------- utils ----------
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
            A.append([x, y, 1, 0, 0, 0, -x*u, -y*u]); B.append(u)
            A.append([0, 0, 0, x, y, 1, -x*v, -y*v]); B.append(v)
        n = 8
        M = [A[i] + [B[i]] for i in range(n)]
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
            if abs(M[pivot][col]) < 1e-12: raise ValueError("Perspective singular")
            M[col], M[pivot] = M[pivot], M[col]
            pv = M[col][col]
            M[col] = [m / pv for m in M[col]]
            for r in range(n):
                if r == col: continue
                f = M[r][col]
                if f != 0:
                    M[r] = [M[r][c] - f * M[col][c] for c in range(n+1)]
        return tuple(M[i][-1] for i in range(n))

    @staticmethod
    def _is_convex_quad(pts):
        def cross(a,b,c): return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        s = [cross(pts[i], pts[(i+1)%4], pts[(i+2)%4]) for i in range(4)]
        return all(v>0 for v in s) or all(v<0 for v in s)

    # ---------- effet ----------
    def apply(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        bg = self._auto_bg(img)

        src = [(0,0), (w,0), (w,h), (0,h)]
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
            dst = [(src[i][0] + offs[i][0], src[i][1] + offs[i][1]) for i in range(4)]
            if self._is_convex_quad(dst): break
        else:
            dst = [(x,y) for (x,y) in src]

        minx = int(math.floor(min(p[0] for p in dst)))
        maxx = int(math.ceil (max(p[0] for p in dst)))
        miny = int(math.floor(min(p[1] for p in dst)))
        maxy = int(math.ceil (max(p[1] for p in dst)))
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
            # recadrage central (peut couper les coins si W/H > w/h)
            left = max(0, (W - w) // 2)
            top  = max(0, (H - h) // 2)
            return warped.crop((left, top, left + w, top + h))

        # --- FIT (LETTERBOX) : jamais de coupe ---
        # si warp plus grand que cadre, on le réduit en gardant le ratio
        scale = min(1.0, min(w / W, h / H))
        newW, newH = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
        if scale < 1.0:
            warped = warped.resize((newW, newH), resample=Image.Resampling.BICUBIC)
            W, H = newW, newH

        canvas = Image.new(img.mode, (w, h), bg)
        x0 = (w - W) // 2
        y0 = (h - H) // 2
        canvas.paste(warped, (x0, y0))
        return canvas

class Skew(AugOp):
    """
    Skew affine, sans coupe :
    - direction: 'x' (x' = x + k*y) ou 'y' (y' = y + k*x)
    - keep_size: True -> letterbox pour conserver (w,h)
    """
    def __init__(self, max_deg: float = 20.0, min_abs: float = 5.0, direction="x", keep_size: bool = True, bg=None):
        super().__init__("Skew")
        self.max_deg = max_deg
        self.min_abs = min_abs
        self.direction = direction
        self.keep_size = keep_size
        self.bg = bg

    def _auto_bg(self, img: Image.Image):
        if self.bg is not None: return self.bg
        if img.mode in ("RGBA", "LA"): return (0,0,0,0)
        if img.mode == "L": return 0
        return (0,0,0)

    def apply(self, img: Image.Image) -> Image.Image:
        angle = _sample_tail(self.min_abs, self.max_deg)
        k = math.tan(math.radians(angle))
        w, h = img.size
        bg = self._auto_bg(img)

        if self.direction == "x":
            # x' = x + k*y  → largeur nécessaire
            W = int(math.ceil(w + abs(k) * h))
            H = h
            # mapping inverse pour PIL.AFFINE: x = x' - k*y'
            # on translate pour éviter des x négatifs
            left_offset = int(math.floor(min(0.0, k * h)))
            data = (1.0, -k, float(left_offset), 0.0, 1.0, 0.0)
        else:
            # y' = y + k*x  → hauteur nécessaire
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

        # Letterbox vers (w,h) : jamais de coupe
        canvas = Image.new(img.mode, (w, h), bg)
        scale = min(w / W, h / H, 1.0)
        newW, newH = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
        if scale < 1.0:
            big = big.resize((newW, newH), Image.Resampling.BICUBIC)
        x0 = (w - big.width) // 2
        y0 = (h - big.height) // 2
        canvas.paste(big, (x0, y0))
        return canvas

class CustomDistortion(A.GridDistortion):
    def __init__(self, distort_limit=0.3, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.distort_limit = distort_limit

    def get_params_dependent_on_data(self, params, data):
        height, width = params["shape"][:2]
        # Create distortion maps - a simple radial distortion in this example
        map_x = np.zeros((height, width), dtype=np.float32)
        map_y = np.zeros((height, width), dtype=np.float32)

        # Calculate distortion center
        center_x = width / 2
        center_y = height / 2

        # Generate distortion maps
        for y in range(height):
            for x in range(width):
                # Distance from center
                dx = (x - center_x) / width
                dy = (y - center_y) / height
                r = np.sqrt(dx * dx + dy * dy)

                # Apply radial distortion
                factor = 1 + self.distort_limit * r
                map_x[y, x] = x + dx * factor
                map_y[y, x] = y + dy * factor

        return {"map_x": map_x, "map_y": map_y}

class Distortion(AugOp):
    """
    Distortion rapide & sûre pour ML (Albumentations ≥1.3).
    mode: 'elastic' (souple, réaliste) | 'grid' (rapide, régulier)
    strength: intensité globale (0.05–0.30 conseillé)
    border_mode (OpenCV int): 4=REFLECT_101 (défaut), 1=REPLICATE, 0=CONSTANT...
    """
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
            # GridDistortion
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
        """Retourne une image PIL transformée, même taille qu'en entrée."""
        h, w = img.height, img.width
        mode = img.mode

        # Gérer RGBA proprement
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

class Crop(AugOp):
    def __init__(self, frac: float = 0.85, min_crop: float = 0.80, max_crop: float = 0.90):
        # берём долю по хвосту (80–90%), чтобы кроп был заметен
        super().__init__("Crop")
        self.min_crop, self.max_crop = min_crop, max_crop
    def apply(self, img: Image.Image) -> Image.Image:
        frac = 1.0 - abs(_sample_tail(1 - self.max_crop, 1 - self.min_crop))
        w, h = img.size
        nw, nh = int(w*frac), int(h*frac)
        left = (w - nw)//2; top = (h - nh)//2
        return img.crop((left, top, left+nw, top+nh)).resize((w, h), Image.BILINEAR)


# class Blur(AugOp):
#     def __init__(self, rmin=0.5, rmax=2.0): 
#         super().__init__("Blur"); self.rmin, self.rmax = rmin, rmax
#     def apply(self, img: Image.Image) -> Image.Image:
#         return img.filter(ImageFilter.GaussianBlur(random.uniform(self.rmin, self.rmax)))

# class Contrast(AugOp):
#     def __init__(self, fmin=0.8, fmax=1.2): 
#         super().__init__("Contrast"); self.fmin, self.fmax = fmin, fmax
#     def apply(self, img: Image.Image) -> Image.Image:
#         return ImageEnhance.Contrast(img).enhance(random.uniform(self.fmin, self.fmax))


# ========== Сервис: перспектива через вычисление коэффициентов ==========
def _perspective(img: Image.Image,
                 src_pts: Sequence[Tuple[float,float]],
                 dst_pts: Sequence[Tuple[float,float]]) -> Image.Image:
    """
    Преобразование PERSPECTIVE для PIL через вычисление 8 коэффициентов.
    """
    def _coefficients(pa, pb):
        # Решаем линсистему на 8 коэффициентов
        A = []
        B = []
        for (x, y), (u, v) in zip(pa, pb):
            A.append([x, y, 1, 0, 0, 0, -u*x, -u*y])
            A.append([0, 0, 0, x, y, 1, -v*x, -v*y])
            B.append(u); B.append(v)
        A = np.asarray(A)
        B = np.asarray(B)
        res = np.linalg.lstsq(A, B, rcond=None)[0]  # 8 coeffs
        return tuple(res.tolist())

    coeffs = _coefficients(src_pts, dst_pts)
    return img.transform(
        img.size, 
        Image.PERSPECTIVE, 
        coeffs, resample=Image.BICUBIC
        )


DEFAULT_SUBJECT_OPS: List[AugOp] = [
    Flip(), Rotate(), Skew(), Shear(), Crop(), Distortion()
]
# EXTRA_OPS: List[AugOp] = [Blur(), Contrast()]


class Augmentor:
    """
    Единая точка входа для:
      - генерации 6 версий одного изображения (для защиты/демо),
      - балансировки директорий (Part 2 — Data augmentation).
    """
    def __init__(self, ops: Iterable[AugOp] | None = None, seed: int | None = None):
        self.ops: List[AugOp] = list(ops) if ops else list(DEFAULT_SUBJECT_OPS)
        if seed is not None:
            random.seed(seed)

    def augment_single_image(self, img_path: Path, out_dir: Path | None = None) -> List[Path]:
        if not img_path.is_file():
            raise FileNotFoundError(f"Image not found: {img_path}")
        if img_path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported extension: {img_path.suffix}")
        out_dir = out_dir or img_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        img = Image.open(img_path).convert("RGB")
        outputs: List[Path] = []
        for op in self.ops:
            aug_img = None
            for _ in range(5):
                candidate = op.apply(img)
                if _is_visibly_different(img, candidate):
                    aug_img = candidate
                    break
            aug_img = aug_img or candidate
            out_name = f"{img_path.stem}_{op.name}{img_path.suffix}"
            out_path = out_dir / out_name
            aug_img.save(out_path)
            outputs.append(out_path)
        return outputs

    def balance_dataset(self, src_dir: Path, dst_dir: Path, split_tag: str = "train") -> Path:
        """
        Копирует src_dir в dst_dir и доводит каждый класс до max_count внутри КАЖДОГО растения.
        Распределяет недостающие изображения ПОРОВНУ по типам аугментаций.
        Структуры, которые поддерживаются:
        - <root>/<Class>/*.jpg            (один уровень классов)
        - <root>/<Plant>/<Class>/*.jpg    (несколько растений)
        """
        if not src_dir.exists() or not src_dir.is_dir():
            raise NotADirectoryError(f"Not a directory: {src_dir}")

        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        def _iter_class_dirs(plant_root: Path):
            return [d for d in sorted(plant_root.iterdir()) if d.is_dir()]

        # определим, это «уровень классов» или «уровень растений»
        top_subdirs = [d for d in sorted(src_dir.iterdir()) if d.is_dir()]
        looks_like_classes = all(any(f.is_file() for f in d.glob("*")) for d in top_subdirs) and \
                            all(d.is_dir() for d in top_subdirs)

        # единый проход: список «растений» (если уровня Plant нет — считаем, что Plant==src_dir)
        plant_dirs: List[Tuple[Path, Path]] = []
        if looks_like_classes:
            plant_dirs.append((src_dir, dst_dir))  # один «виртуальный» plant
        else:
            for plant in top_subdirs:
                if _iter_class_dirs(plant):
                    plant_dirs.append((plant, dst_dir / plant.name))

        manifest_rows: List[List[str]] = []

        def _next_free_path(p: Path) -> Path:
            """Если файл существует, добавляем суффикс _1, _2, ..."""
            if not p.exists():
                return p
            base = p.stem
            ext = p.suffix
            i = 1
            while True:
                cand = p.with_name(f"{base}_{i}{ext}")
                if not cand.exists():
                    return cand
                i += 1

        for plant_src, plant_dst in plant_dirs:
            plant_dst.mkdir(parents=True, exist_ok=True)

            class_dirs = _iter_class_dirs(plant_src)
            if not class_dirs:
                continue

            # считаем размеры
            counts: Dict[str, int] = {d.name: sum(1 for _ in iter_images(d)) for d in class_dirs}
            if not counts or max(counts.values()) <= 0:
                continue
            max_count = max(counts.values())

            # копируем оригиналы
            for class_dir in class_dirs:
                cls = class_dir.name
                dst_class = plant_dst / cls
                dst_class.mkdir(parents=True, exist_ok=True)

                images = list(iter_images(class_dir))
                for p in images:
                    out = dst_class / p.name
                    out = _next_free_path(out)
                    shutil.copy(p, out)
                    manifest_rows.append([str(out), cls, plant_src.name, split_tag, "Original"])

            # добираем недостающее — ПОРОВНУ по операциям
            ops = list(self.ops)
            m = len(ops)

            for class_dir in class_dirs:
                cls = class_dir.name
                dst_class = plant_dst / cls
                images = list(iter_images(class_dir))
                need = max_count - len(images)
                if need <= 0:
                    continue

                base = need // m
                rem = need % m
                # план применения операций: равномерно + остаток по первым операциям
                plan_counts = [base + (1 if i < rem else 0) for i in range(m)]

                # будем по циклу перебирать исходники, чтобы не тащить один и тот же
                src_cycle = images.copy()
                if not src_cycle:
                    continue
                idx = 0

                for op, cnt in zip(ops, plan_counts):
                    for _ in range(cnt):
                        src_img = src_cycle[idx % len(src_cycle)]
                        idx += 1

                        orig = Image.open(src_img).convert("RGB")

                        # до 5 попыток — чтобы изменения были видимы
                        aug = None
                        last = None
                        for _try in range(5):
                            candidate = op.apply(orig)
                            last = candidate
                            if _is_visibly_different(orig, candidate):
                                aug = candidate
                                break
                        aug = aug or last

                        out_name = f"{Path(src_img).stem}_{op.name}{Path(src_img).suffix}"
                        out_path = _next_free_path(dst_class / out_name)
                        aug.save(out_path)
                        manifest_rows.append([str(out_path), cls, plant_src.name, split_tag, op.name])

        # manifest_csv = dst_dir.parent / "manifest.csv"
        manifest_csv = Path("data") / "manifest.csv"
        write_manifest(manifest_rows, manifest_csv)
        return dst_dir
