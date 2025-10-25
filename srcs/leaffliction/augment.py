from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Iterable, Sequence, Tuple, Dict
from PIL import Image, ImageFilter, ImageEnhance
import random
import shutil
import math
import numpy as np

from utils.config import IMAGE_EXTS
from utils.io import iter_images, write_manifest

from PIL import ImageChops, ImageStat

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
        return img.rotate(angle, resample=Image.BICUBIC, expand=False)

class Shear(AugOp):
    def __init__(self, shear_deg: float = 15.0, min_abs: float = 5.0):
        super().__init__("Shear")
        self.shear_deg = shear_deg
        self.min_abs = min_abs
    def apply(self, img: Image.Image) -> Image.Image:
        k = math.tan(math.radians(_sample_tail(self.min_abs, self.shear_deg)))
        w, h = img.size
        return img.transform((w, h), Image.AFFINE, (1, k, 0, 0, 1, 0), resample=Image.BICUBIC)

# class Skew(AugOp):
#     def __init__(self, px: int = 10, min_px: int = 3):
#         super().__init__("Skew")
#         self.px = px
#         self.min_px = min_px
#     def apply(self, img: Image.Image) -> Image.Image:
#         w, h = img.size
#         def rand_px():  # хвост по пикселям
#             return int(abs(_sample_tail(self.min_px, self.px)))
#         src = [(0,0),(w,0),(w,h),(0,h)]
#         dst = [(rand_px(), 0), (w - rand_px(), 0), (w, h), (0, h)]
#         return _perspective(img, src, dst)
class Skew(AugOp):
    """Более выраженный наклон"""
    def __init__(self, px: int = 20, min_px: int = 8):  # было 10/3
        super().__init__("Skew")
        self.px = px
        self.min_px = min_px
    def apply(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        def rand_px():
            return int(abs(_sample_tail(self.min_px, self.px)))
        src = [(0,0),(w,0),(w,h),(0,h)]
        dst = [(rand_px(), 0),
               (w - rand_px(), 0),
               (w - rand_px(), h),
               (rand_px(), h)]
        return _perspective(img, src, dst)

# class Distortion(AugOp):
#     def __init__(self, px: int = 10, min_px: int = 3):
#         super().__init__("Distortion")
#         self.px = px
#         self.min_px = min_px
#     def apply(self, img: Image.Image) -> Image.Image:
#         w, h = img.size
#         def rand_px():
#             return int(abs(_sample_tail(self.min_px, self.px)))
#         src = [(0,0),(w,0),(w,h),(0,h)]
#         dst = [
#             (rand_px(), rand_px()),
#             (w - rand_px(), rand_px()),
#             (w - rand_px(), h - rand_px()),
#             (rand_px(), h - rand_px()),
#         ]
#         return _perspective(img, src, dst)
class Distortion(AugOp):
    """Более заметное искажение"""
    def __init__(self, px: int = 15, min_px: int = 5):  # было 10/3
        super().__init__("Distortion")
        self.px = px
        self.min_px = min_px
    def apply(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        def rand_px():
            return int(abs(_sample_tail(self.min_px, self.px)))
        src = [(0,0),(w,0),(w,h),(0,h)]
        dst = [
            (rand_px(), rand_px()),
            (w - rand_px(), rand_px()),
            (w - rand_px(), h - rand_px()),
            (rand_px(), h - rand_px())
        ]
        return _perspective(img, src, dst)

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

        manifest_csv = dst_dir.parent / "manifest.csv"
        write_manifest(manifest_rows, manifest_csv)
        return dst_dir


    # def balance_dataset(self, src_dir: Path, dst_dir: Path, split_tag: str = "train") -> Path:
    #     """
    #     Создаёт копию src_dir в dst_dir, доводя классы до max_count общего максимума.
    #     Структуры, которые поддерживаются:
    #     - <root>/<Class>/*.jpg            (один уровень классов)
    #     - <root>/<Plant>/<Class>/*.jpg    (несколько растений)
    #     """
    #     if not src_dir.exists() or not src_dir.is_dir():
    #         raise NotADirectoryError(f"Not a directory: {src_dir}")

    #     if dst_dir.exists():
    #         shutil.rmtree(dst_dir)
    #     dst_dir.mkdir(parents=True, exist_ok=True)
    
    #     class_dirs = [d for d in sorted(src_dir.iterdir()) if d.is_dir()]
    #     if not class_dirs:
    #         raise ValueError(f"No class subdirectories under: {src_dir}")

    #     counts = {d.name: sum(1 for _ in iter_images(d)) for d in class_dirs}
    #     if not counts or max(counts.values()) == 0:
    #         raise ValueError(f"No images found under any class in: {src_dir}")
    #     max_count = max(counts.values())

    #     manifest_rows: List[List[str]] = []
    #     for class_dir in class_dirs:
    #         cls = class_dir.name
    #         plant = class_dir.parent.name
    #         dst_class = dst_dir / cls
    #         dst_class.mkdir(parents=True, exist_ok=True)

    #         images = list(iter_images(class_dir))
    #         for p in images:
    #             out = dst_class / p.name
    #             shutil.copy(p, out)
    #             manifest_rows.append([str(out), cls, plant, split_tag, "Original"])

    #         need = max_count - len(images)
    #         for _ in range(need):
    #             src_img = random.choice(images)
    #             img = Image.open(src_img).convert("RGB")
    #             op = random.choice(self.ops)
    #             aug = op.apply(img)
    #             out_name = f"{src_img.stem}_{op.name}{src_img.suffix}"
    #             out = dst_class / out_name
    #             aug.save(out)
    #             manifest_rows.append([str(out), cls, plant, split_tag, op.name])

    #     manifest_csv = dst_dir.parent / "manifest.csv"
    #     write_manifest(manifest_rows, manifest_csv)
    #     return dst_dir
