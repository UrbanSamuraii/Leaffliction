#!/usr/bin/env python3
import random
from pathlib import Path
from PIL import Image, ImageFilter
import torchvision.transforms.functional as F
import shutil

# --- CONFIGURATION ---
train_dir = Path("data/train")
augmented_dir = Path("data/train_augmented")
augmented_dir.mkdir(parents=True, exist_ok=True)

# --- CLEAN EXISTING DIRECTORIES ---
if augmented_dir.exists():
    shutil.rmtree(augmented_dir)  # Delete old contents
augmented_dir.mkdir(parents=True, exist_ok=True)

# --- RANDOM AUGMENTATION FUNCTION ---
def random_augment(img):
    """Apply one random augmentation to the image and return (aug_img, name_suffix)."""
    choice = random.choice([
        "rotate",
        "blur",
        "contrast",
        "scale",
        "brightness",
        "projective"
    ])

    if choice == "rotate":
        angle = random.uniform(-15, 15)
        return img.rotate(angle), choice

    elif choice == "blur":
        radius = random.uniform(0.5, 2.0)
        return img.filter(ImageFilter.GaussianBlur(radius)), choice

    elif choice == "contrast":
        factor = random.uniform(0.7, 1.3)
        return F.adjust_contrast(img, factor), choice

    elif choice == "scale":
        w, h = img.size
        zoom_factor = random.uniform(1.1, 1.4)  # zoom in 10–40%
        new_w, new_h = int(w / zoom_factor), int(h / zoom_factor)
        left = random.randint(0, w - new_w)
        top = random.randint(0, h - new_h)
        right = left + new_w
        bottom = top + new_h
        cropped = img.crop((left, top, right, bottom))
        zoomed = cropped.resize((w, h), Image.BILINEAR)
        return zoomed, "zoom"

    elif choice == "brightness":
        factor = random.uniform(0.7, 1.3)
        return F.adjust_brightness(img, factor), choice

    elif choice == "projective":
        # Apply mild random perspective warp
        w, h = img.size
        startpoints = [(0,0),(w,0),(w,h),(0,h)]
        endpoints = [
            (random.randint(0,10), random.randint(0,10)),
            (w - random.randint(0,10), random.randint(0,10)),
            (w - random.randint(0,10), h - random.randint(0,10)),
            (random.randint(0,10), h - random.randint(0,10))
        ]
        coeffs = F._get_perspective_coeffs(startpoints, endpoints)
        return img.transform(img.size, Image.PERSPECTIVE, coeffs), choice


# --- FIND MAX CLASS SIZE ---
class_counts = {c.name: len(list(c.glob("*.*"))) for c in train_dir.iterdir() if c.is_dir()}
max_count = max(class_counts.values())
print(f"Max class size: {max_count}\n")

# --- AUGMENT AND COPY IMAGES ---
for class_folder in train_dir.iterdir():
    if not class_folder.is_dir():
        continue
    class_name = class_folder.name
    images = list(class_folder.glob("*.*"))
    current_count = len(images)
    needed = max_count - current_count

    # Create target folder
    target_folder = augmented_dir / class_name
    target_folder.mkdir(parents=True, exist_ok=True)

    # Copy original images
    for img_path in images:
        shutil.copy(img_path, target_folder / img_path.name)

    # Create augmented images
    if needed > 0:
        print(f"Augmenting {class_name}: {current_count} → {max_count} images ({needed} new)")
        for i in range(needed):
            img_path = random.choice(images)
            img = Image.open(img_path).convert("RGB")
            aug_img, aug_type = random_augment(img)

            new_name = f"{img_path.stem}_{aug_type}{img_path.suffix.lower()}"
            aug_img.save(target_folder / new_name)
    else:
        print(f"{class_name} already has {current_count} images, no augmentation needed.")

print("\nAugmentation complete! Full, balanced dataset saved in:")
print(f"{augmented_dir}")
