from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Optional

import cv2
import numpy as np
from plantcv import plantcv as pcv

from utils.config import IMAGE_EXTS
from utils.io import iter_images


def _ensure_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


def _to_bgr(img: np.ndarray) -> np.ndarray:
    """PlantCV обычно хранит в RGB; OpenCV ожидает BGR при imwrite."""
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def _draw_points(img: np.ndarray, pts: Iterable[Tuple[int, int]],
                 color: Tuple[int, int, int], radius: int = 3) -> np.ndarray:
    out = img.copy()
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), radius, color, -1)
    return out


@dataclass(frozen=True)
class TransformOp:
    """Базовый класс операции трансформации."""
    name: str

    def apply(self, img_rgb: np.ndarray,
              ctx: Dict[str, np.ndarray]) -> Tuple[str, np.ndarray, Dict[str, np.ndarray]]:
        """
        Выполнить операцию.
        :param img_rgb: входное изображение RGB (uint8, HxWxC)
        :param ctx: контекст между шагами (можно передавать mask, roi и т.п.)
        :return: (suf, out_img_rgb, new_ctx_items)
        """
        raise NotImplementedError


class SaveOriginal(TransformOp):
    def __init__(self) -> None:
        super().__init__("original")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        return "figure_IV_1_original", img_rgb, {}


class GaussianBlur(TransformOp):
    def __init__(self, ksize: Tuple[int, int] = (3, 3)) -> None:
        super().__init__("gaussian_blur")
        self.ksize = ksize

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        gray_l = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="l")
        blur = pcv.gaussian_blur(img=gray_l, ksize=self.ksize)
        # для контраста — нормализуем
        blur = cv2.normalize(blur, None, 0, 255, cv2.NORM_MINMAX)
        vis = cv2.cvtColor(_ensure_uint8(blur), cv2.COLOR_GRAY2RGB)
        return "figure_IV_2_gaussian_blur", vis, {"gray_l": gray_l, "blur_l": blur}


class BinaryMask(TransformOp):
    def __init__(self, threshold: int = 0):
        super().__init__("mask")
        self.threshold = int(threshold)

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        # L-канал → Otsu → зачистка
        gray_l = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="l")
        bin_mask = pcv.threshold.otsu(gray_img=gray_l, object_type="light")  # uint8 0/255
        bin_mask = pcv.fill_holes(bin_mask)
        bin_mask = pcv.erode(bin_mask, ksize=3, i=1)
        bin_mask = pcv.dilate(bin_mask, ksize=3, i=1)

        # Как в сабже: белый фон, лист остаётся «как есть»
        masked = pcv.apply_mask(img=img_rgb, mask=bin_mask, mask_color="white")
        return "figure_IV_3_mask", masked, {"mask": bin_mask, "gray_l": gray_l}


class RoiObjects(TransformOp):
    def __init__(self) -> None:
        super().__init__("roi_objects")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        mask = ctx.get("mask")
        if mask is None:
            gray = cv2.cvtColor(_to_bgr(img_rgb), cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Bounding box по маске
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return "figure_IV_4_roi_objects", img_rgb, {"roi_mask": mask}

        # берём самый крупный объект (лист)
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        # зелёная заливка по маске + синяя рамка по bbox
        vis = img_rgb.copy()
        green = np.full_like(vis, (0, 255, 0))
        vis = np.where(mask[..., None] > 0, green, vis)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 6)  # синяя рамка, потолще

        return "figure_IV_4_roi_objects", vis, {"roi_mask": mask}


class AnalyzeObject(TransformOp):
    def __init__(self) -> None:
        super().__init__("analyze_object")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        mask = ctx.get("roi_mask") or ctx.get("mask")
        if mask is None:
            gray = cv2.cvtColor(_to_bgr(img_rgb), cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        vis = img_rgb.copy()
        try:
            out = pcv.analyze.size(img=img_rgb, labeled_mask=mask)
            if isinstance(out, np.ndarray):
                vis = out
        except TypeError:
            out = pcv.analyze.size(img=img_rgb, mask=mask)
            if isinstance(out, np.ndarray):
                vis = out
        except Exception:
            pass

        # Добавим «розовые» линии и центр (визуально ближе к сабжу)
        h, w = mask.shape[:2]
        color = (255, 0, 255)  # magenta
        thickness = 5
        # главный bbox
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(c)
            cx, cy = x + bw // 2, y + bh // 2
            cv2.line(vis, (x, cy), (x + bw, cy), color, thickness)
            cv2.line(vis, (cx, y), (cx, y + bh), color, thickness)
            cv2.circle(vis, (cx, cy), 12, color, -1)

        return "figure_IV_5_analyze_object", vis, {}


class Pseudolandmarks(TransformOp):
    def __init__(self) -> None:
        super().__init__("pseudolandmarks")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        mask = ctx.get("roi_mask") or ctx.get("mask")
        if mask is None:
            gray = cv2.cvtColor(_to_bgr(img_rgb), cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        top, bot, center = pcv.homology.x_axis_pseudolandmarks(img=img_rgb, mask=mask)

        def _to_xy(pts):
            xy = []
            for p in pts:
                if isinstance(p, (list, tuple)):
                    p = p[0] if len(p) and isinstance(p[0], (list, tuple)) else p
                    if len(p) >= 2:
                        xy.append((int(p[0]), int(p[1])))
            return xy

        top_xy = _to_xy(top)
        bot_xy = _to_xy(bot)
        cen_xy = _to_xy(center)

        vis = img_rgb.copy()
        vis = _draw_points(vis, top_xy, (255, 0, 0), 6)      # синие в BGR → (255,0,0)
        vis = _draw_points(vis, cen_xy, (0, 165, 255), 6)    # оранжевые (BGR)
        vis = _draw_points(vis, bot_xy, (255, 0, 255), 6)    # маджента

        return "figure_IV_6_pseudolandmarks", vis, {}


class ColorHistogram(TransformOp):
    def __init__(self, bins: int = 32) -> None:
        super().__init__("color_histogram")
        self.bins = bins

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        # Рисуем гистограмму трёх каналов в одно изображение (белый фон)
        h, w = 360, 480
        canvas = np.full((h, w, 3), 255, np.uint8)

        hist_r = cv2.calcHist([_to_bgr(img_rgb)], [2], None, [self.bins], [0, 256]).flatten()
        hist_g = cv2.calcHist([_to_bgr(img_rgb)], [1], None, [self.bins], [0, 256]).flatten()
        hist_b = cv2.calcHist([_to_bgr(img_rgb)], [0], None, [self.bins], [0, 256]).flatten()

        def draw_hist(y0: int, label: str, hist: np.ndarray, color: Tuple[int, int, int]):
            block_h = 100
            x_margin = 20
            y_margin = 15
            x0, y_base = x_margin, y0 + block_h
            if hist.max() > 0:
                hist = hist / hist.max()
            step = (w - 2 * x_margin) / (len(hist) - 1)
            pts = []
            for i, v in enumerate(hist):
                x = int(x0 + i * step)
                y = int(y_base - v * (block_h - y_margin))
                pts.append((x, y))
            for i in range(len(pts) - 1):
                cv2.line(canvas, pts[i], pts[i + 1], color, 2)
            cv2.putText(canvas, label, (x0, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        draw_hist(20, "Red", hist_r, (0, 0, 255))
        draw_hist(140, "Green", hist_g, (0, 128, 0))
        draw_hist(260, "Blue", hist_b, (255, 0, 0))

        return "figure_IV_7_color_histogram", canvas[:, :, ::-1], {}  # BGR->RGB


DEFAULT_TRANSFORMS: List[TransformOp] = [
    SaveOriginal(),
    GaussianBlur(),
    BinaryMask(),
    RoiObjects(),
    AnalyzeObject(),
    Pseudolandmarks(),
    ColorHistogram(),
]


class Transformer:
    """
    Единая точка входа:
      - одиночное изображение → показать 6+ трансформаций
      - директория → сохранить результаты в dst
    """
    def __init__(self, ops: Iterable[TransformOp] | None = None) -> None:
        self.ops: List[TransformOp] = list(ops) if ops else list(DEFAULT_TRANSFORMS)

    def _safe_run(self, img_rgb: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        outputs: List[Tuple[str, np.ndarray]] = []
        ctx: Dict[str, np.ndarray] = {}
        for op in self.ops:
            try:
                suf, out_img, new_ctx = op.apply(img_rgb, ctx)
                outputs.append((suf, _ensure_uint8(out_img)))
                if new_ctx:
                    ctx.update(new_ctx)
            except Exception as e:
                # не падаем — пишем «заглушку» с причиной
                fallback = img_rgb.copy()
                cv2.putText(
                    fallback,
                    f"{op.name} failed: {type(e).__name__}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1,
                )
                outputs.append((f"{op.name}_error", fallback))
        return outputs

    def transform_image(self, img_path: Path) -> List[Tuple[str, np.ndarray]]:
        if not img_path.is_file():
            raise FileNotFoundError(f"Image not found: {img_path}")
        if img_path.suffix.lower() not in {e.lower() for e in IMAGE_EXTS}:
            raise ValueError(f"Unsupported extension: {img_path.suffix}")

        img, _, _ = pcv.readimage(filename=str(img_path))  # RGB np.uint8
        return self._safe_run(img)

    def transform_dir(self, src_dir: Path, dst_dir: Path) -> Path:
        if not src_dir.exists() or not src_dir.is_dir():
            raise NotADirectoryError(f"Not a directory: {src_dir}")
        dst_dir.mkdir(parents=True, exist_ok=True)

        for img_path in iter_images(src_dir):
            outs = self.transform_image(img_path)
            stem = img_path.stem
            for suf, out in outs:
                out_name = f"{stem}_{suf}{img_path.suffix}"
                out_file = dst_dir / out_name
                cv2.imwrite(str(out_file), _to_bgr(out))
        return dst_dir
