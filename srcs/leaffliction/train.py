#!/usr/bin/env python3
import sys
from pathlib import Path
from collections import defaultdict
# import shutil
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from separator import split_dataset
from augmentation import augment_training_data

# CONFIGURATION
VAL_DIR = Path("data/val")
BATCH_SIZE = 30
EPOCHS = 3
LR = 1e-3
IMG_SIZE = 128

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 train.py <source_directory>")
        sys.exit(1)
    source_dir = sys.argv[1]

    print("Splitting dataset...")
    split_dataset(source_dir)
    print("\nAugmenting training data...")
    augment_training_data()

    train_dir = Path("data/train_augmented")
    model_path = f"leaf_classifier_cpu.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")
    if device.type == "cuda":
        # torch.backends.cudnn.benchmark = True
        model_path = Path("leaf_classifier_cuda.pth")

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
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(train_dataset.classes)
    print(f"Classes: {train_dataset.classes}")

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=LR)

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
                print(f"  Batch {batch_idx}/{len(train_loader)} - Current Loss: {loss.item():.4f}")

        epoch_loss = running_loss / len(train_dataset)

        model.eval()
        correct, total = 0, 0
        misclassified = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

                for i in range(len(labels)):
                    if preds[i] != labels[i]:
                        true_label = val_dataset.classes[labels[i]]
                        pred_label = val_dataset.classes[preds[i]]
                        misclassified.append((true_label, pred_label))

        val_acc = correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f}, Val Accuracy: {val_acc:.4f}")

        if misclassified:
            print(f"\n❌ Misclassified samples ({len(misclassified)} total):")
        else:
            print("\n✅ No misclassifications in this epoch!")

        error_counts = defaultdict(lambda: defaultdict(int))
        for true_label, pred_label in misclassified:
            error_counts[true_label][pred_label] += 1
        print(f"\n📊 Misclassifications by class:")
        for true_label, preds in error_counts.items():
            total_errors = sum(preds.values())
            print(f"  {true_label}: {total_errors} errors")
            for pred_label, count in preds.items():
                print(f"    → {pred_label}: {count}")

    torch.save({
        "state_dict": model.state_dict(),
        "classes": train_dataset.classes,}, model_path)
    print(f"\n✅ Model saved to {model_path}")

    print("\nCreating zip package...")
    output_zip = Path("training_results.zip")
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(model_path)
        for path in Path("data/train_augmented").rglob("*"):
            zipf.write(path, path.relative_to("data"))
    print(f"📦 Created zip archive: {output_zip.resolve()}")

if __name__ == "__main__":
    main()
