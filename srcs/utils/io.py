from pathlib import Path
import csv
from typing import Dict, List
import hashlib

from .config import IMAGE_EXTS


def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def write_manifest(rows, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "label", "plant", "split", "aug"])
        w.writerows(rows)


def make_manifest(root: Path, split_map: dict[Path, str], aug_map: dict[Path, str], out_csv: Path):
    rows = []
    for img in iter_images(root):
        cls = img.parent.name
        plant = img.parent.parent.name
        split = split_map.get(img, "")
        aug = aug_map.get(img, "Original")
        rows.append([str(img), cls, plant, split, aug])
    write_manifest(rows, out_csv)


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def make_signature(zip_path: Path, out_txt: Path):
    out_txt.write_text(f"{sha1_file(zip_path)} {zip_path.name}\n")


def _is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS


def _looks_like_plant_dir(d: Path) -> bool:
    """Каталог похож на plant, если внутри есть подкаталоги-классы с картинками."""
    if not d.is_dir():
        return False
    try:
        for sub in d.iterdir():
            if sub.is_dir():
                if any(_is_image(f) for f in sub.iterdir() if f.is_file()):
                    return True
        return False
    except PermissionError:
        return False


def _find_plant_dirs(root: Path) -> List[Path]:
    """Если root — plant-дир, вернём его; иначе найдём все подпапки-планты под root."""
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    if _looks_like_plant_dir(root):
        return [root]

    candidates = [d for d in sorted(root.iterdir()) if d.is_dir()]
    plant_dirs = [d for d in candidates if _looks_like_plant_dir(d)]
    if not plant_dirs:
        raise ValueError(
            f"No plant directories found under: {root}\n"
            "Expected layout like:\n"
            "  <root>/Apple/apple_healthy/...\n"
            "  <root>/Grape/grape_* /...\n"
        )
    return plant_dirs


# сканирование/подсчёты
def build_distribution(root_dir: Path) -> Dict[str, Dict[str, int]]:
    """
    Возвращает структуру {plant: {class_label: count, ...}, ...}.
    Считает только файлы-изображения в директориях классов (без рекурсии глубже).
    """
    result: Dict[str, Dict[str, int]] = {}
    for plant_dir in _find_plant_dirs(root_dir):
        plant = plant_dir.name
        class_dirs = [d for d in sorted(plant_dir.iterdir()) if d.is_dir()]
        if not class_dirs:
            raise ValueError(
                f"No class subdirectories in: {plant_dir}\n"
                "Expected e.g.: apple_healthy/, apple_black_rot/, ..."
            )
        counts = {}
        for d in class_dirs:
            cnt = sum(1 for f in d.iterdir() if _is_image(f))
            counts[d.name] = cnt
        if all(v == 0 for v in counts.values()):
            raise ValueError(
                f"No images found under any class in: {plant_dir}\n"
                "Accepted extensions: " + ", ".join(sorted(IMAGE_EXTS))
            )
        result[plant] = counts
    return result
