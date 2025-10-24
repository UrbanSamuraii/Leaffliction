#!/usr/bin/env python3

import sys
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms, models


CKPT = Path("leaf_classifier_cpu.pth")

tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def main():
    if len(sys.argv) != 2:
        print("Usage: ./predict.py <image_path>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.is_file():
        print(f"[Error] Image not found: {img_path}")
        sys.exit(1)

    if not CKPT.is_file():
        print(f"[Error] Model checkpoint not found: {CKPT}")
        sys.exit(1)

    try:
        ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"[Error] Failed to load checkpoint: {e}")
        sys.exit(1)

    classes = ckpt.get("classes")
    if not classes:
        print("[Error] Invalid checkpoint: missing 'classes'")
        sys.exit(1)

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        pred = model(x).argmax(1).item()

    print(f"Predicted class: {classes[pred]}")


if __name__ == "__main__":
    main()
