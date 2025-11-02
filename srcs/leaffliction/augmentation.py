#!/usr/bin/env python3
import random
from pathlib import Path
from PIL import Image, ImageFilter
import torchvision.transforms.functional as F
import shutil


def augment_training_data(
        train_path="data/train", aug_path="data/train_augmented"):
    train_dir = Path(train_path)
    augmented_dir = Path(aug_path)

    if augmented_dir.exists():
        shutil.rmtree(augmented_dir)
    augmented_dir.mkdir(parents=True, exist_ok=True)

    def random_augment(img):
        choice = random.choice(
            ["rotate", "blur", "contrast", "scale", "brightness", "proj"])
        if choice == "rotate":
            return img.rotate(random.uniform(-15, 15)), choice
        elif choice == "blur":
            return img.filter(
                ImageFilter.GaussianBlur(random.uniform(0.5, 2.0))), choice
        elif choice == "contrast":
            return F.adjust_contrast(img, random.uniform(0.7, 1.3)), choice
        elif choice == "scale":
            w, h = img.size
            zoom_factor = random.uniform(1.1, 1.4)
            new_w, new_h = int(w / zoom_factor), int(h / zoom_factor)
            left = random.randint(0, w - new_w)
            top = random.randint(0, h - new_h)
            cropped = img.crop((left, top, left + new_w, top + new_h))
            return cropped.resize((w, h), Image.BILINEAR), "zoom"
        elif choice == "brightness":
            return F.adjust_brightness(img, random.uniform(0.7, 1.3)), choice
        elif choice == "proj":
            w, h = img.size
            startpoints = [(0, 0), (w, 0), (w, h), (0, h)]
            endpoints = [(random.randint(0, 10), random.randint(0, 10)),
                         (w-random.randint(0, 10), random.randint(0, 10)),
                         (w-random.randint(0, 10), h-random.randint(0, 10)),
                         (random.randint(0, 10), h-random.randint(0, 10))]
            coeffs = F._get_perspective_coeffs(startpoints, endpoints)
            return img.transform(img.size, Image.PERSPECTIVE, coeffs), choice

    class_counts = {c.name: len(list(c.glob("*.*")))
                    for c in train_dir.iterdir() if c.is_dir()}
    max_count = max(class_counts.values())
    print(f"Max class size (original): {max_count}\n")

    for class_folder in train_dir.iterdir():
        if not class_folder.is_dir():
            continue

        images = list(class_folder.glob("*.*"))

        target_folder = augmented_dir / class_folder.name
        target_folder.mkdir(parents=True, exist_ok=True)

        for img_path in images:
            shutil.copy(img_path, target_folder / img_path.name)

        current_count = len(list(target_folder.glob("*.*")))
        needed = max_count - current_count

        if needed > 0:
            print(f"{class_folder.name}: {current_count} → "
                  f"{max_count} images ({needed} new)")
            for _ in range(needed):
                img_path = random.choice(images)
                img = Image.open(img_path).convert("RGB")
                aug_img, aug_type = random_augment(img)
                new_name = (f"{img_path.stem}_{aug_type}_"
                            f"{random.randint(0,9999)}"
                            f"{img_path.suffix.lower()}")
                aug_img.save(target_folder / new_name)
        else:
            print(f"{class_folder.name} already has {current_count} images.")

    print(f"Augmentation complete! New dataset saved in: {augmented_dir}")


if __name__ == "__main__":
    augment_training_data()
