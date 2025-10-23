#!/usr/bin/env python3
import random
import shutil
import sys
from pathlib import Path

# --- CONFIGURATION ---
split_ratio = 0.9  # 90% train, 10% val
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}

# --- VALIDATE ARGUMENTS ---
if len(sys.argv) != 2:
    print("Usage: ./separator.py <source_directory>")
    sys.exit(1)

source_dir = Path(sys.argv[1])
if not source_dir.exists() or not source_dir.is_dir():
    print(f"Error: '{source_dir}' is not a valid directory.")
    sys.exit(1)

# --- OUTPUT DIRECTORIES ---
train_dir = Path("data/train")
val_dir = Path("data/val")

train_dir.mkdir(parents=True, exist_ok=True)
val_dir.mkdir(parents=True, exist_ok=True)

# --- CLEAN EXISTING DIRECTORIES ---
for d in [train_dir, val_dir]:
    if d.exists():
        shutil.rmtree(d)  # Delete old contents
    d.mkdir(parents=True, exist_ok=True)  # Recreate empty directory

# --- COLLECT IMAGES ---
all_images = [p for p in source_dir.rglob("*") if p.is_file() and p.suffix in image_exts]
print(f"Found {len(all_images)} images in '{source_dir}'.")

# --- GROUP IMAGES BY CLASS (parent folder name) ---
images_by_class = {}
for img_path in all_images:
    class_name = img_path.parent.name
    images_by_class.setdefault(class_name, []).append(img_path)

# --- CREATE CLASS FOLDERS ---
for class_name in images_by_class:
    (train_dir / class_name).mkdir(parents=True, exist_ok=True)
    (val_dir / class_name).mkdir(parents=True, exist_ok=True)

# --- SPLIT & COPY ---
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

print(f"\n✅ Done! {train_count} training and {val_count} validation images created.")
print(f"📂 Saved in:\n - {train_dir}\n - {val_dir}")
