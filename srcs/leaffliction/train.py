#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from pathlib import Path
from collections import defaultdict

# AH 1640 ABR 620 AR 275 AS 629
# GH 422 GBR 1178 GE 1382 GS 1075
# CONFIGURATION
train_dir = Path("data/train_augmented")
val_dir = Path("data/val")
batch_size = 30
num_epochs = 3
learning_rate = 1e-3
model_save_path = "data/leaf_classifier_cpu.pth"
image_size = 128       # smaller images for CPU speed

# DEVICE SETUP
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True
else:
    device = torch.device("cpu")
    print("⚠️ Using CPU (no CUDA available)")

model_save_path = f"leaf_classifier_{device.type}.pth"

# DATA TRANSFORMS
train_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# DATASETS & DATALOADERS
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

num_classes = len(train_dataset.classes)
print(f"Classes: {train_dataset.classes}")

# MODEL SETUP (ResNet18)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace final layer
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# LOSS & OPTIMIZER
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=learning_rate)

# TRAINING LOOP (CPU-friendly)
for epoch in range(num_epochs):
    print(f"\nEpoch [{epoch+1}/{num_epochs}]")
    
    # --- Training ---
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

    # --- VALIDATION PHASE ---
    model.eval()
    correct = 0
    total = 0
    misclassified = []  # store error cases

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            # update totals
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # find misclassified samples
            for i in range(len(labels)):
                if preds[i] != labels[i]:
                    true_label = val_dataset.classes[labels[i]]
                    pred_label = val_dataset.classes[preds[i]]
                    misclassified.append((true_label, pred_label))

    val_acc = correct / total
    print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {epoch_loss:.4f}, Val Accuracy: {val_acc:.4f}")

    # --- PRINT MISCLASSIFICATIONS ---
    if misclassified:
        print(f"\n❌ Misclassified samples ({len(misclassified)} total):")
    else:
        print("\n✅ No misclassifications in this epoch!")

    # --- GROUPED SUMMARY ---
    error_counts = defaultdict(lambda: defaultdict(int))
    for true_label, pred_label in misclassified:
        error_counts[true_label][pred_label] += 1

    print(f"\n📊 Misclassifications by class:")
    for true_label, preds in error_counts.items():
        total_errors = sum(preds.values())
        print(f"  {true_label}: {total_errors} errors")
        for pred_label, count in preds.items():
            print(f"    → {pred_label}: {count}")

# SAVE MODEL
# torch.save(model.state_dict(), model_save_path)
torch.save({
    "state_dict": model.state_dict(),
    "classes": train_dataset.classes,
}, model_save_path)
print(f"\n✅ Model saved to {model_save_path}")
