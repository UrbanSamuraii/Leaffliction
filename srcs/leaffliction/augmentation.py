import random
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
import shutil

# --- CONFIGURATION ---
train_dir = Path("../../leaves/train")           # original training data
augmented_dir = Path("../../leaves/train_augmented")  # target augmented folder
augmented_dir.mkdir(parents=True, exist_ok=True)

# --- AUGMENTATION TRANSFORMS ---
augment_transforms = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.RandomAffine(degrees=0, shear=10)
])

# --- FIND MAX CLASS SIZE ---
class_counts = {c.name: len(list(c.glob("*.*"))) for c in train_dir.iterdir() if c.is_dir()}
max_count = max(class_counts.values())
print(f"Max class size: {max_count}")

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
            aug_img = augment_transforms(img)
            aug_img.save(target_folder / f"{img_path.stem}_aug_{i}.jpg")
    else:
        print(f"{class_name} already has {current_count} images, no augmentation needed.")

print("\n✅ Augmentation complete! Full folders saved in:", augmented_dir)
