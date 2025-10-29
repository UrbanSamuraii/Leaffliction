from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Optional

import cv2
import numpy as np
from plantcv import plantcv as pcv
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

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
        try:
            roi = pcv.roi.rectangle(img=img_rgb, x=128, y=128, h=128, w=128)
            a_gray = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="a")
            bin_mask = pcv.threshold.otsu(gray_img=a_gray, object_type="dark")
            cleaned_mask = pcv.fill(bin_img=bin_mask, size=50)
            filtered_mask = pcv.roi.filter(mask=cleaned_mask, roi=roi, roi_type="partial")
            out = pcv.analyze.size(img=img_rgb, labeled_mask=filtered_mask, n_labels=2)
            if isinstance(out, np.ndarray): # Convert red outlines to blue
                bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                mask_red = (bgr[..., 2] > 150) & (bgr[..., 1] < 80) & (bgr[..., 0] < 80)
                bgr[mask_red] = (255, 0, 0)
                vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        except Exception as e:
            print("error in AnalyzeObject:", e)
            raise
        return "figure_IV_5_analyze_object", vis, {"labeled": out}


class Pseudolandmarks(TransformOp):
    def __init__(self) -> None:
        super().__init__("analyze_object")

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        try:
            roi = pcv.roi.rectangle(img=img_rgb, x=128, y=128, h=128, w=128)
            a_gray = pcv.rgb2gray_lab(rgb_img=img_rgb, channel="a")
            bin_mask = pcv.threshold.otsu(gray_img=a_gray, object_type="dark")
            cleaned_mask = pcv.fill(bin_img=bin_mask, size=50)
            filtered_mask = pcv.roi.filter(mask=cleaned_mask, roi=roi, roi_type="partial")
            top, bottom, center_v = pcv.homology.x_axis_pseudolandmarks(img=img_rgb, mask=filtered_mask)
            out = img_rgb.copy()

            for pts, color in zip([top, bottom, center_v], [(0,0,255),(255,0,255),(255,80,0)]):
                for (x, y) in pts.reshape(-1, 2):
                    cv2.circle(out, (int(x), int(y)), radius=4, color=color, thickness=-1)

        except Exception as e:
            print("error in Pseudolandmarks:", e)
            raise
        return "figure_IV_6_pseudolandmarks", out, {"labeled": out}


class ColorHistogram(TransformOp):
    def __init__(self, bins: int = 142) -> None:
        super().__init__("color_histogram")
        self.bins = bins

    def apply(self, img_rgb: np.ndarray, ctx: Dict[str, np.ndarray]):
        # Convert to color spaces
        img_bgr = _to_bgr(img_rgb)
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        img_hls = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HLS)
        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)

        # Compute histograms
        hists = {
            "red":  cv2.calcHist([img_bgr], [2], None, [self.bins], [0, 256]).flatten(),
            "green": cv2.calcHist([img_bgr], [1], None, [self.bins], [0, 256]).flatten(),
            "blue": cv2.calcHist([img_bgr], [0], None, [self.bins], [0, 256]).flatten(),
            "hue": cv2.calcHist([img_hsv], [0], None, [self.bins], [0, 180]).flatten(),
            "saturation": cv2.calcHist([img_hsv], [1], None, [self.bins], [0, 256]).flatten(),
            "value": cv2.calcHist([img_hsv], [2], None, [self.bins], [0, 256]).flatten(),
            "lightness": cv2.calcHist([img_hls], [1], None, [self.bins], [0, 256]).flatten(),
            "blue-yellow": cv2.calcHist([img_lab], [2], None, [self.bins], [0, 256]).flatten(),
            "green-magenta": cv2.calcHist([img_lab], [1], None, [self.bins], [0, 256]).flatten(),
        }

        # Normalize to proportion (% of total pixels)
        total_pixels = img_rgb.shape[0] * img_rgb.shape[1]
        for k, v in hists.items():
            if v.max() > 0:
                # hists[k] = (v / total_pixels) * 100
                v = (v / total_pixels) * 100
                v = gaussian_filter1d(v, sigma=1.5)  # smooth curve
                hists[k] = v

        # Colors for each curve (Matplotlib color names)
        colors = {
            "red": "red",
            "green": "green",
            "blue": "blue",
            "hue": "purple",
            "saturation": "orange",
            "value": "brown",
            "lightness": "gray",
            "blue-yellow": "gold",
            "green-magenta": "magenta",
        }

        # plotting
        plt.style.use("seaborn-v0_8-darkgrid")
        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_facecolor("#EAEAF2")
        ax.set_facecolor("#EAEAF2")
        ax.grid(color="white")

        for label, hist in hists.items():
            ax.plot(hist, color=colors[label], label=label, linewidth=1.6)

        ax.set_xlabel("Pixel intensity")
        ax.set_ylabel("Proportion of pixels (%)")
        ax.set_title("Figure IV.7: Color histogram")
        ax.legend(title="color Channel", fontsize=8)
        plt.tight_layout()

        return "figure_IV_7_color_histogram", None, {}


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
                # outputs.append((suf, _ensure_uint8(out_img)))
                if out_img is not None:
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
