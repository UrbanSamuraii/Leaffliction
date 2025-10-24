# separator.py
#!/usr/bin/env python3
import random
import shutil
from pathlib import Path

def split_dataset(source_dir_path: str, split_ratio=0.9):
    source_dir = Path(source_dir_path)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}

    if not source_dir.exists() or not source_dir.is_dir():
        raise ValueError(f"'{source_dir}' is not a valid directory.")

    train_dir = Path("data/train")
    val_dir = Path("data/val")

    # Clean existing directories
    for d in [train_dir, val_dir]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # Collect images
    all_images = [p for p in source_dir.rglob("*") if p.is_file() and p.suffix in image_exts]

    # Group images by class
    images_by_class = {}
    for img_path in all_images:
        class_name = img_path.parent.name
        images_by_class.setdefault(class_name, []).append(img_path)

    # Create class folders
    for class_name in images_by_class:
        (train_dir / class_name).mkdir(parents=True, exist_ok=True)
        (val_dir / class_name).mkdir(parents=True, exist_ok=True)

    # Split & copy
    train_count, val_count = 0, 0
    for class_name, images in images_by_class.items():
        random.shuffle(images)
        split_point = int(len(images) * split_ratio)
        train_images = images[:split_point]
        val_images = images[split_point:]

        for img_path in train_images:
            shutil.copy(img_path, train_dir / class_name / img_path.name)
            train_count += 1

        for img_path in val_images:
            shutil.copy(img_path, val_dir / class_name / img_path.name)
            val_count += 1

    print(f"Done! {train_count} training and {val_count} validation images created.")
    print(f"Saved in:\n - {train_dir}\n - {val_dir}")
