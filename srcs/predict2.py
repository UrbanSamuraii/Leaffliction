#!/usr/bin/env python3
import argparse
import io
import sys
import zipfile
import torch

from pathlib import Path
from PIL import Image
from torchvision import transforms, models
import matplotlib.pyplot as plt

try:
    import rembg
    _HAS_REMBG = True
except Exception:
    _HAS_REMBG = False

DEFAULT_ZIP = Path("training_results.zip")
CPU_PTH = Path("leaf_classifier_cpu.pth")
CUDA_PTH = Path("leaf_classifier_cuda.pth")

TF = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def _setup_backend():
    try:
        import matplotlib
        matplotlib.rcParams["toolbar"] = "none"
    except Exception:
        pass


def _load_ckpt_from_zip(zip_path: Path):
    if not zip_path.is_file():
        return None
    with zipfile.ZipFile(zip_path, "r") as zf:
        pth_name = next((n for n in zf.namelist() if n.endswith(".pth")), None)
        if not pth_name:
            return None
        with zf.open(pth_name) as f:
            buf = io.BytesIO(f.read())
            ckpt = torch.load(buf, map_location="cpu")
            return ckpt


def _load_ckpt_from_file(pth_path: Path):
    if not pth_path.is_file():
        return None
    ckpt = torch.load(pth_path, map_location="cpu")
    return ckpt


def _find_checkpoint(cli_zip: Path | None, cli_pth: Path | None):
    if cli_pth:
        ckpt = _load_ckpt_from_file(cli_pth)
        if ckpt is not None:
            return ckpt, f"{cli_pth}"
    if cli_zip:
        ckpt = _load_ckpt_from_zip(cli_zip)
        if ckpt is not None:
            return ckpt, f"{cli_zip}"
    ckpt = _load_ckpt_from_zip(DEFAULT_ZIP)
    if ckpt is not None:
        return ckpt, f"{DEFAULT_ZIP}"
    for p in (CPU_PTH, CUDA_PTH):
        ckpt = _load_ckpt_from_file(p)
        if ckpt is not None:
            return ckpt, f"{p}"
    return None, None


def _load_image(path: Path) -> Image.Image:
    if not path.is_file():
        print(f"[Error] Image not found: {path}", file=sys.stderr)
        sys.exit(1)
    try:
        img = Image.open(path).convert("RGB")
        return img
    except Exception as e:
        print(f"[Error] Failed to open image: {path} ({e})", file=sys.stderr)
        sys.exit(1)


def _build_model(classes: list[str], state_dict: dict):
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(state_dict)
    model.eval()
    return model


def parse_args():
    ap = argparse.ArgumentParser(
        description="Predict leaf disease from an image.")
    ap.add_argument("image_path", type=Path,
                    help="Path to image file " +
                    "(e.g. ./Apple/apple_healthy/image (1).JPG)")
    ap.add_argument("--zip", type=Path, default=None,
                    help="Path to training_results.zip (optional)")
    ap.add_argument("--pth", type=Path, default=None,
                    help="Path to a .pth checkpoint (optional)")
    return ap.parse_args()


def main():
    try:
        _setup_backend()
        args = parse_args()

        # load checkpoint
        ckpt, src = _find_checkpoint(args.zip, args.pth)
        if ckpt is None:
            print("[Error] No checkpoint found. "
                  "Provide --zip or --pth, "
                  "or put training_results.zip in CWD.",
                  file=sys.stderr)
            return 1

        classes = ckpt.get("classes")
        state = ckpt.get("state_dict")
        if not isinstance(classes, (list, tuple)) or not state:
            print("[Error] Invalid checkpoint format: "
                  "missing 'classes' or 'state_dict'.",
                  file=sys.stderr)
            return 1

        # build model
        model = _build_model(list(classes), state)

        # load image
        img = _load_image(args.image_path)

        # predict
        x = TF(img).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
            pred_idx = int(logits.argmax(1).item())
            predicted = classes[pred_idx]

        print(f"Predicted class: {predicted}")

        # optional visuals
        try:
            if _HAS_REMBG:
                removed = rembg.remove(img)
                img_no_bg = removed.convert("RGBA")
                white_bg = Image.new("RGB", img_no_bg.size, (255, 255, 255))
                white_bg.paste(img_no_bg, mask=img_no_bg.split()[3])
                right = white_bg
                # right_title = "No background"
            else:
                right = img.copy()
                # right_title = "Preview"
        except Exception:
            right = img.copy()
            # right_title = "Preview"

        fig, axs = plt.subplots(1, 2, figsize=(7, 4))
        fig.patch.set_facecolor("black")
        axs[0].imshow(img)
        # axs[0].set_title("Original", color="white")
        axs[0].axis("off")

        axs[1].imshow(right)
        # axs[1].set_title(right_title, color="white")
        axs[1].axis("off")

        fig.text(0.5, 0.04, f"DL classification • Predicted: {predicted}",
                 ha="center", fontsize=12, color="#00d05a")
        plt.tight_layout(rect=[0, 0.07, 1, 1])
        plt.show()
        return 0

    except KeyboardInterrupt:
        print("\n[Predict] Aborted by Ctrl-C", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"[Predict] Unexpected error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
