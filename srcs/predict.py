#!/usr/bin/env python3

import sys
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms, models


CKPT = "srcs/data/leaf_classifier_cpu.pth"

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
        print(f"Not found: {img_path}")
        sys.exit(1)

    ckpt = torch.load(CKPT, map_location="cpu")
    classes = ckpt["classes"]

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        pred = model(x).argmax(1).item()

    print(classes[pred])


if __name__ == "__main__":
    main()
