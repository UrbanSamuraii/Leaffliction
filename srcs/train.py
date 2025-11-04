#!/usr/bin/env python3
import sys
import zipfile
import torch
import signal
import cv2
import shutil
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from collections import defaultdict
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from utils.separator import split_dataset
from utils.utils_transform import BinaryMask
from utils.augment import Augmentor

# CONFIGURATION
VAL_DIR = Path("data/val")
BATCH = 21
EPOCHS = 100
LR = 3e-3
IMG_SIZE = 128
EARLY_STOP_ACC = 0.90


def handle_sigint(sig, frame):
    print("\n🛑 Training interrupted by user. Exiting...")
    sys.exit(0)


signal.signal(signal.SIGINT, handle_sigint)


def apply_binmask(input_dir="data/augmented_directory",
                  output_dir="data/analyzed_directory"):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    # Remove the directory if it already exists
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transformer = BinaryMask()

    for class_dir in input_dir.iterdir():
        if not class_dir.is_dir():
            continue
        class_out_dir = output_dir / class_dir.name
        class_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path in class_dir.glob("*.*"):
            img_rgb = cv2.cvtColor(
                cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            try:
                suf, transformed_img, _ = transformer.apply(img_rgb, ctx={})
                out_path = class_out_dir / img_path.name
                cv2.imwrite(
                    str(out_path),
                    cv2.cvtColor(transformed_img, cv2.COLOR_RGB2BGR))
            except Exception as e:
                print(f"⚠️ Error processing {img_path}: {e}")

    print(f"\n✅ All images processed and saved to: {output_dir}")
    return output_dir


def main():
    if len(sys.argv) != 2:
        print("Usage: ./train.py <source_directory>")
        sys.exit(1)
    source_dir = sys.argv[1]

    print("Splitting dataset...")
    split_dataset(source_dir)
    print("\nAugmenting training data...")

    aug = Augmentor()
    train_path = Path("data/train")
    augmented_path = Path("data/augmented_directory")
    aug.balance_dataset(train_path, augmented_path)
    print("💾 Augmentation complete!")
    # apply AnalyzeObject to see how it performs (worse)
    # transformed_path = Path("data/analyzed_directory")
    # train_dir = apply_binmask(augmented_path, transformed_path)

    train_dir = Path("data/augmented_directory")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path("leaf_classifier_cuda.pth" if device.type == "cuda" else
                      "leaf_classifier_cpu.pth")

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH, shuffle=False)

    num_classes = len(train_dataset.classes)
    print(f"Classes: {train_dataset.classes}")

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=LR)

    best_val = 0
    best_state = None

    # training loop here
    for epoch in range(EPOCHS):
        print(f"\nEpoch [{epoch+1}/{EPOCHS}]")

        model.train()
        running_loss = 0.0
        for batch_idx, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

            if batch_idx % 10 == 0 or batch_idx == len(train_loader):
                print(f"Batch {batch_idx}/{len(train_loader)}"
                      f" - Current Loss: {loss.item():.4f}")

        epoch_loss = running_loss / len(train_dataset)

        model.eval()
        correct, total = 0, 0
        miss = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

                for true, pred in zip(labels, preds):
                    if pred != true:
                        true_class = val_dataset.classes[true]
                        pred_class = val_dataset.classes[pred]
                        miss.append((true_class, pred_class))

        val_acc = correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f},"
              f"Val Accuracy: {val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            best_state = {
                "state_dict": model.state_dict(),
                "classes": train_dataset.classes,
            }
            print(f"New best checkpoint (val_acc={best_val:.4f})")

        if val_acc >= EARLY_STOP_ACC:
            print(f"\n🎯 Target accuracy ({EARLY_STOP_ACC*100:.1f}%) reached!")
            print("💾 Saving model and exiting early...")
            if best_state:
                torch.save(best_state, model_path)
            finalize_training(model_path)
            sys.exit(0)

        if miss:
            print(f"\n❌ Misclassified samples ({len(miss)} total):")

        error_counts = defaultdict(lambda: defaultdict(int))
        for true_label, pred_label in miss:
            error_counts[true_label][pred_label] += 1
        print("\n📊 Misclassifications by class:")
        for true_label, preds in error_counts.items():
            total_errors = sum(preds.values())
            print(f"  {true_label}: {total_errors} errors")
            for pred_label, count in preds.items():
                print(f"    → {pred_label}: {count}")

    to_save = best_state if best_state is not None else {
        "state_dict": model.state_dict(),
        "classes": train_dataset.classes,
    }
    torch.save(to_save, model_path)
    print(f"\n✅ Model saved to {model_path} (best val_acc={best_val:.4f})")

    finalize_training(model_path)


def finalize_training(model_path: Path):
    print("\nCreating zip package...")
    output_zip = Path("training_results.zip")
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(model_path)
        model_path.unlink()
        for path in Path("data/augmented_directory").rglob("*"):
            zipf.write(path, path.relative_to("data"))
        for path in Path("data/val").rglob("*"):
            zipf.write(path, path.relative_to("data"))
    print(f"📦 Created zip archive: {output_zip.resolve()}")


if __name__ == "__main__":
    main()
