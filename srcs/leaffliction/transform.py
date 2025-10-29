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
        return "figure_IV_1_original", img_rgb.copy(), {}


class GaussianBlur(TransformOp):
    def __init__(self, ksize: Tuple[int, int] = (7, 7)) -> None:
        super().__init__("gaussian_blur")
        self.ksize = ksize

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        gray_l = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="l") # illumination

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)) # contrast
        eq = clahe.apply(gray_l)

        blur = cv2.GaussianBlur(eq, self.ksize, 0) # blur
        t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        soft_mask = np.clip((t - blur + 30) * 3.8, 0, 255).astype(np.uint8) # inversion
        soft_mask = cv2.GaussianBlur(soft_mask, (5, 5), 0) # softness

        vis = cv2.cvtColor(_ensure_uint8(soft_mask), cv2.COLOR_GRAY2RGB) # result
        return "figure_IV_2_gaussian_blur", vis, {
            "gray_l": gray_l,
            "threshold": t,
            "blur": soft_mask
        }


class BinaryMask(TransformOp):
    def __init__(self, threshold: int = 0, preview: str = "natural"):
        super().__init__("mask")
        self.threshold = int(threshold)
        self.preview = preview

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        H, W = img_rgb.shape[:2]

        L = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="l").astype(np.uint8)
        A = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="a").astype(np.uint8)

        m_leaf = pcv.threshold.otsu(gray_img=L, object_type="dark")  # 0/255 # лист + тень

        m = max(2, int(0.05 * min(H, W)))
        border = np.zeros((H, W), np.uint8)
        border[:m, :] = 255; border[-m:, :] = 255; border[:, :m] = 255; border[:, -m:] = 255
        bg_mask = (border > 0) & (m_leaf == 0)
        bgA = float(A[bg_mask].mean()) if bg_mask.any() else float(A.mean())

        GREEN_DELTA = 6.0 # фон
        BROWN_TOLERANCE = 12.0  # допуск на коричневые пятна

        leaf_like = (
            (A.astype(np.float32) < bgA - GREEN_DELTA) |
            ((A.astype(np.float32) < bgA + BROWN_TOLERANCE) & (L < 100))
        ).astype(np.uint8) * 255

        leaf_mask = cv2.bitwise_and(m_leaf, leaf_like) # маска листа

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN,  k3, iterations=1)
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, k5, iterations=1)

        white_ratio = float((leaf_mask > 0).sum()) / leaf_mask.size
        if white_ratio > 0.85:
            leaf_mask = cv2.bitwise_not(leaf_mask)

        if self.preview == "binary":
            vis = np.zeros_like(img_rgb)
            vis[leaf_mask > 0] = (255, 255, 255)
        else:
            masked = pcv.apply_mask(img=img_rgb, mask=leaf_mask, mask_color="white")
            vis = masked

        # bgL_p25 = float(np.percentile(L[bg_mask], 25)) if bg_mask.any() else float(np.percentile(L, 25))
        # shadow_T = max(5, int(bgL_p25 - 6))

        return "figure_IV_3_mask", vis, {
            "mask": leaf_mask,
            "bg_A": bgA,
            "L": L,
            # "shadow_T": shadow_T,
        }


class RoiObjects(TransformOp):
    def __init__(self) -> None:
        super().__init__("roi_objects")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        mask = ctx.get("mask")
        if mask is None:
            gray = cv2.cvtColor(_to_bgr(img_rgb), cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return "figure_IV_4_roi_objects", img_rgb, {"roi_mask": mask}

        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        vis = img_rgb.copy()
        green = np.full_like(vis, (0, 255, 0))
        vis = np.where(mask[..., None] > 0, green, vis)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 8)  # синяя, потолще

        return "figure_IV_4_roi_objects", vis, {"roi_mask": mask}


class AnalyzeObject(TransformOp):
    def __init__(self) -> None:
        super().__init__("analyze_object")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        vis = img_rgb.copy()
        tmp = img_rgb
        try:
            roi = pcv.roi.rectangle(img=tmp, x=128, y=128, h=128, w=128)
            a_gray = pcv.rgb2gray_lab(rgb_img=tmp, channel="a")
            bin_mask = pcv.threshold.otsu(gray_img=a_gray, object_type="dark")
            cleaned_mask = pcv.fill(bin_img=bin_mask, size=50)
            filtered_mask = pcv.roi.filter(mask=cleaned_mask, roi=roi, roi_type="partial")
            out = pcv.analyze.size(img=tmp, labeled_mask=filtered_mask, n_labels=2)
            # if isinstance(out, np.ndarray): # Красные линии по умолчанию идут в библиотеке plantcv
            #     vis = out
            if isinstance(out, np.ndarray): # это смена красного на синий
                bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                mask_red = (bgr[..., 2] > 150) & (bgr[..., 1] < 80) & (bgr[..., 0] < 80)
                bgr[mask_red] = (255, 0, 0)  # синий (в BGR)
                vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print("pcv.roi.filter failed:", e)
            raise

        return "figure_IV_5_analyze_object", vis, {"labeled": out}


class Pseudolandmarks(TransformOp):
    def __init__(self) -> None:
        super().__init__("pseudolandmarks")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        def _largest_filled(mask: np.ndarray) -> np.ndarray:
            m = ((mask > 0).astype(np.uint8) * 255)
            num, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
            if num > 1:
                keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                mm = np.zeros_like(m); mm[lab == keep] = 255; m = mm
            try:
                m = pcv.fill(bin_img=m, size=50)
            except Exception:
                pass
            return ((m > 0).astype(np.uint8) * 255)

        def _pad(img: np.ndarray, mask: np.ndarray, pad: int = 20):
            ip = cv2.copyMakeBorder(img,  pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            mp = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            return ip, mp, pad

        def _unpack_pts(pts):
            out = []
            if pts is None:
                return out
            # list[(x,y)], list[[x,y]], np.ndarray Nx2, или list([[ [x,y] ]])
            for p in pts:
                if isinstance(p, (list, tuple, np.ndarray)):
                    q = p
                    while isinstance(q, (list, tuple, np.ndarray)) and len(q) > 0 and isinstance(q[0], (list, tuple, np.ndarray)):
                        q = q[0]
                    if len(q) >= 2:
                        out.append((int(q[0]), int(q[1])))
            return out

        def _rotate(img, mask, deg):
            try:
                rot = pcv.transform.rotate(img=img, mask=mask, rotation_deg=deg)
                # В разных версиях PlantCV rotate возвращает (img, mask) или dict
                if isinstance(rot, (list, tuple)) and len(rot) >= 2:
                    return rot[0], rot[1]
                if isinstance(rot, dict):
                    return rot.get("img", img), rot.get("mask", mask)
            except Exception:
                pass
            return img, mask

        base = ctx.get("mask") # исходная маска
        if base is None or base.max() == 0:
            gray = cv2.cvtColor(_to_bgr(img_rgb), cv2.COLOR_BGR2GRAY)
            _, base = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        sil = _largest_filled(base) # чистый силуэт

        if sil.max() == 0:
            return "figure_IV_6_pseudolandmarks", img_rgb, {}

        img_pad, sil_pad, pad = _pad(img_rgb, sil, pad=24) # паддинг

        try:
            so = pcv.spatial_orientation(img=img_pad, mask=sil_pad)
            angle = float(so.get("angle", 0.0)) # угол главной оси
        except Exception:
            angle = 0.0

        scenarios = []
        # A) Повернуть так, чтобы длинная ось легла по X и вызвать x_axis
        scenarios.append(("x_axis_rot", -angle, "x"))
        # B) То же, но y_axis (на случай вытянутых по вертикали)
        scenarios.append(("y_axis_rot", -angle, "y"))
        # C) Без поворота — x_axis
        scenarios.append(("x_axis_raw", 0.0, "x"))
        # D) Без поворота — y_axis
        scenarios.append(("y_axis_raw", 0.0, "y"))

        vis = img_rgb.copy()
        got = False

        for name, deg, which in scenarios:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            sil_n = cv2.morphologyEx(sil_pad, cv2.MORPH_CLOSE, k, 1)
            
            img_r, sil_r = _rotate(img_pad, sil_n, deg) # поворот картинки и маски

            try:
                if which == "x":
                    top, bot, ctr = pcv.homology.x_axis_pseudolandmarks(img=img_r, mask=sil_r)
                else:
                    top, bot, ctr = pcv.homology.y_axis_pseudolandmarks(img=img_r, mask=sil_r)
            except Exception:
                continue

            H, W = img_pad.shape[:2]
            M = cv2.getRotationMatrix2D((W/2, H/2), -deg, 1.0)  # обратный к deg
            def unrot(pts):
                out = []
                for (x, y) in _unpack_pts(pts):
                    v = np.array([x, y, 1.0], dtype=np.float32)
                    xr, yr = (M @ v)
                    out.append((int(xr - pad), int(yr - pad)))
                return out

            top_u = unrot(top)
            bot_u = unrot(bot)
            ctr_u = unrot(ctr)

            vis = _draw_points(vis, top_u, (0, 0, 255), 7)      # синий (RGB: top)
            vis = _draw_points(vis, ctr_u, (255, 79, 0), 7)    # оранжевый (RGB)
            vis = _draw_points(vis, bot_u, (255, 0, 255), 7)    # маджента
            got = True
            break

        if not got:
            return "figure_IV_6_pseudolandmarks", img_rgb, {}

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

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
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
