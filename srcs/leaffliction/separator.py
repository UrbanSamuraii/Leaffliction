import random
import shutil
from pathlib import Path

# --- CONFIGURATION ---
# base_dir = Path("../../leaves/images")  # original images
# train_dir = Path("../../leaves/train")
# val_dir = Path("../../leaves/val")
BASE_DIRS = [Path("srcs/Apple"), Path("srcs/Grape")]
train_dir = Path("srcs/data/train")
val_dir   = Path("srcs/data/val")
split_ratio = 0.9  # 80% train, 20% val
image_ext = ".JPG"
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}

# --- CREATE TARGET DIRECTORIES ---
train_dir.mkdir(parents=True, exist_ok=True)
val_dir.mkdir(parents=True, exist_ok=True)

# --- COLLECT ALL IMAGES RECURSIVELY ---
# all_images = list(base_dir.glob(f"**/*{image_ext}"))
all_images = []
for root in BASE_DIRS:
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in image_exts:
            all_images.append(p)
print(f"Found {len(all_images)} images total.")

# --- GROUP IMAGES BY CLASS (based on parent folder name) ---
images_by_class = {}
for img_path in all_images:
    class_name = img_path.parent.name
    if class_name not in images_by_class:
        images_by_class[class_name] = []
    images_by_class[class_name].append(img_path)

# --- CREATE CLASS SUBFOLDERS ---
for class_name in images_by_class:
    (train_dir / class_name).mkdir(exist_ok=True)
    (val_dir / class_name).mkdir(exist_ok=True)

# --- SPLIT & COPY IMAGES TO TRAIN / VAL ---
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

print(f"\nDone! {train_count} training and {val_count} validation images created.")
print(f"Saved in:\n - {train_dir}\n - {val_dir}")
