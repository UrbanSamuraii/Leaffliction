#!/usr/bin/env python3
import io
import sys
import rembg
import zipfile
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torchvision import transforms, models

ZIP_PATH = Path("training_results.zip")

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
    image_in_zip = sys.argv[1]
    if not ZIP_PATH.is_file():
        print(f"[Error] Zip archive not found: {ZIP_PATH}")
        sys.exit(1)

    with zipfile.ZipFile(ZIP_PATH, "r") as zipf:
        pth_file = next((name for name in zipf.namelist() if name.endswith(".pth")), None)

        with zipf.open(pth_file) as f:
            ckpt_bytes = f.read()
            ckpt = torch.load(io.BytesIO(ckpt_bytes), map_location="cpu", weights_only=True)

        classes = ckpt.get("classes")

        if image_in_zip not in zipf.namelist():
            print(f"[Error] Image not found in zip: {image_in_zip}")
            sys.exit(1)
        with zipf.open(image_in_zip) as f:
            img = Image.open(f).convert("RGB")

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # prediction happening here
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        pred = model(x).argmax(1).item()
        predicted_class = classes[pred]
    print(f"Predicted class: {predicted_class}")

    # visual stuff
    removed = rembg.remove(img)
    img_no_bg = removed.convert("RGBA")
    fig, axs = plt.subplots(1, 2, figsize=(7, 4))
    fig.patch.set_facecolor("black")
    axs[0].imshow(img)
    white_bg = Image.new("RGB", img_no_bg.size, (255, 255, 255))
    white_bg.paste(img_no_bg, mask=img_no_bg.split()[3])
    axs[1].imshow(white_bg)
    fig.text(0.05, 0.1, "===", ha="left", fontsize=16, fontweight="medium", color="white")
    fig.text(0.5, 0.1, "DL classification", ha="center", fontsize=16, fontweight="bold", color="white")
    fig.text(0.95, 0.1, "===", ha="right", fontsize=16, fontweight="semibold", color="white")
    fig.text(0.5, 0.03, "Class predicted : ", ha="right", fontsize=12, color="white", fontweight="semibold")
    fig.text(0.5, 0.03, f"{predicted_class}", ha="left", fontsize=12, color="#008d34", fontweight="semibold")
    plt.tight_layout(rect=[0, 0.15, 1, 1])
    plt.show()


if __name__ == "__main__":
    main()
