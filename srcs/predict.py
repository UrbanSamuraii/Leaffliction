#!/usr/bin/env python3
import io
import sys
import rembg
import zipfile
import torch
import signal
import argparse

from PIL import Image
from pathlib import Path
from torchvision import transforms, models
import matplotlib.pyplot as plt

ZIP_PATH = Path("training_results.zip")

tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def handle_sigint(sig, frame):
    print("\n🛑 Training interrupted by user. Exiting...")
    sys.exit(0)


signal.signal(signal.SIGINT, handle_sigint)


def setup_backend():
    try:
        import matplotlib
        matplotlib.rcParams["toolbar"] = "none"
    except Exception:
        pass


def load_model_from_zip(zip_path: Path):
    """Load model checkpoint and class labels from zip archive."""
    if not zip_path.is_file():
        print(f"[Error] Zip archive not found: {zip_path}")
        sys.exit(1)

    with zipfile.ZipFile(zip_path, "r") as zipf:
        pth_file = next(
            (name for name in zipf.namelist() if name.endswith(".pth")), None)
        if not pth_file:
            print("[Error] No .pth file found in zip archive.")
            sys.exit(1)

        with zipf.open(pth_file) as f:
            ckpt_bytes = f.read()
            ckpt = torch.load(io.BytesIO(ckpt_bytes),
                              map_location="cpu",
                              weights_only=True)
        classes = ckpt.get("classes")
    return ckpt, classes


def predict_image(img: Image.Image, model, classes):
    """Run model prediction on the given image."""
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        pred = model(x).argmax(1).item()
    return classes[pred]


def visualize(img, predicted):
    """Show original and background-removed images with labels."""
    removed = rembg.remove(img)
    img_no_bg = removed.convert("RGBA")

    fig, axs = plt.subplots(1, 2, figsize=(7, 4))
    fig.patch.set_facecolor("black")
    axs[0].imshow(img)

    white_bg = Image.new("RGB", img_no_bg.size, (255, 255, 255))
    white_bg.paste(img_no_bg, mask=img_no_bg.split()[3])
    axs[1].imshow(white_bg)

    fig.text(0.05, 0.1, "===", ha="left", fontsize=16, color="white")
    fig.text(
        0.5, 0.1, "DL classification", ha="center", fontsize=16, color="white")
    fig.text(0.95, 0.1, "===", ha="right", fontsize=16, color="white")
    fig.text(
        0.5, 0.03, "Class predicted :", ha="right", fontsize=12, color="white")
    fig.text(
        0.5, 0.03, f" {predicted}", ha="left", fontsize=12, color="#008d34")

    plt.tight_layout(rect=[0, 0.15, 0.95, 1])
    plt.show()


def main():
    setup_backend()
    parser = argparse.ArgumentParser(
        description="Predict image class using model (from zip or file)."
    )
    parser.add_argument("image_path", help="Path to the image or image in zip")
    parser.add_argument("--zip", action="store_true",
                        help="Use image from zip archive (default: False)")
    args = parser.parse_args()

    ckpt, classes = load_model_from_zip(ZIP_PATH)

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    if args.zip:
        # read image from inside zip
        with zipfile.ZipFile(ZIP_PATH, "r") as zipf:
            if args.image_path not in zipf.namelist():
                print(f"[Error] Image not found in zip: {args.image_path}")
                sys.exit(1)
            with zipf.open(args.image_path) as f:
                img = Image.open(f).convert("RGB")
    else:
        # read image from file system
        image_file = Path(args.image_path)
        if not image_file.is_file():
            print(f"[Error] Image file not found: {image_file}")
            sys.exit(1)
        img = Image.open(image_file).convert("RGB")

    predicted = predict_image(img, model, classes)
    print(f"Predicted class: {predicted}")
    visualize(img, predicted)


if __name__ == "__main__":
    main()
