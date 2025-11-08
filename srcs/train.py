#!/usr/bin/env python3
import os
import sys
import yaml
import time
import zipfile
import torch
import signal
import cv2
import shutil
import torch.nn as nn
import torch.optim as optim
from contextlib import nullcontext
from tqdm.auto import tqdm
from rich.console import Console

from pathlib import Path
from collections import defaultdict
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from utils.separator import split_dataset
from utils.utils_transform import BinaryMask
from utils.augment import Augmentor

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def default_num_workers():
    cpu_count = os.cpu_count() or 2
    if sys.platform == "darwin":
        return min(4, max(1, cpu_count // 2))
    return max(1, cpu_count - 1)


def load_config():
    cfg_env = os.environ.get("LEAFFLICTION_CONFIG")
    cfg_path = Path(cfg_env) if cfg_env else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        print(f"[error] Configuration file not found: {cfg_path}")
        sys.exit(1)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


CONFIG = load_config()
TRAINING_CFG = CONFIG.get("training", {})
DATALOADER_CFG = CONFIG.get("dataloader", {})
PRECISION_CFG = CONFIG.get("precision", {})

VAL_DIR = Path("data/val")
AUGMENTED_DIR = Path("data/augmented_directory")
ANALYZED_DIR = Path("data/analyzed_directory")

BATCH = int(os.environ.get("BATCH_SIZE", TRAINING_CFG.get("batch_size", 16)))
EPOCHS = int(TRAINING_CFG.get("epochs", 100))
LR = float(TRAINING_CFG.get("learning_rate", 3e-3))
IMG_SIZE = int(TRAINING_CFG.get("image_size", 128))
EARLY_STOP_ACC = float(TRAINING_CFG.get("early_stop_accuracy", 0.90))
ENV_NUM_WORKERS = os.environ.get("NUM_WORKERS")
PREFETCH_FACTOR = DATALOADER_CFG.get("prefetch_factor", 2)
MATMUL_PRECISION = PRECISION_CFG.get("matmul")
console = Console()


def handle_sigint(sig, frame):
    print("\nTraining interrupted by user. Exiting...")
    sys.exit(0)


signal.signal(signal.SIGINT, handle_sigint)


def _mps_available():
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def select_device():
    """Select training device with optional override via TORCH_DEVICE env."""
    requested = os.environ.get("TORCH_DEVICE", "").strip().lower()
    valid = {"cuda", "cpu", "mps"}

    def warn_unavailable(name):
        print(
            f"[warn] Requested device '{name}' is not available, "
            "falling back.")

    if requested:
        if requested not in valid:
            print(f"[warn] Unknown TORCH_DEVICE '{requested}', ignoring.")
        elif requested == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            warn_unavailable("cuda")
        elif requested == "mps":
            if _mps_available():
                return torch.device("mps")
            warn_unavailable("mps")
        else:  # cpu
            return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if _mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if device.type == "mps":
        # return torch.autocast(device_type="mps", dtype=torch.float16)
        try:
            return torch.autocast(device_type="mps", dtype=torch.float16)
        except RuntimeError:
            return nullcontext()

    return nullcontext()


def format_duration(seconds: float) -> str:
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours}h {minutes}m {seconds:.1f}s"
    if minutes:
        return f"{minutes}m {seconds:.1f}s"
    return f"{seconds:.1f}s"


def apply_binmask(input_dir=AUGMENTED_DIR,
                  output_dir=ANALYZED_DIR):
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
                print(f"Error processing {img_path}: {e}")

    print(f"\nAll images processed and saved to: {output_dir}")
    return output_dir


def main():
    if len(sys.argv) != 2:
        print("Usage: ./train.py <source_directory>")
        sys.exit(1)
    source_dir = sys.argv[1]

    with console.status("Splitting dataset...", spinner="dots"):
        split_dataset(source_dir)
    console.print("\n[bold]Augmenting training data...[/bold]")

    aug = Augmentor()
    train_path = Path("data/train")
    augmented_path = AUGMENTED_DIR
    with console.status("Balancing & augmenting dataset...", spinner="line"):
        aug.balance_dataset(train_path, augmented_path)
    # apply AnalyzeObject to see how it performs (worse)
    # transformed_path = Path("data/analyzed_directory")
    # train_dir = apply_binmask(augmented_path, transformed_path)

    train_dir = AUGMENTED_DIR

    device = select_device()
    console.print(f"Using device: [bold]{device.type}[/bold]")
    if device.type == "cuda":
        if MATMUL_PRECISION:
            torch.backends.cuda.matmul.fp32_precision = MATMUL_PRECISION
        else:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    model_filename = (f"leaf_classifier_{device.type}.pth"
                      if device.type != "cpu" else "leaf_classifier_cpu.pth")
    model_path = Path(model_filename)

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
    pin_memory = device.type == "cuda"

    effective_workers = resolve_num_workers(device.type)
    if (device.type == "mps" and effective_workers == 0
            and ENV_NUM_WORKERS is None):
        print("[info] DataLoader workers disabled for MPS (see config.yaml).")

    loader_kwargs = dict(
        batch_size=BATCH,
        num_workers=effective_workers,
        pin_memory=pin_memory,
    )
    if effective_workers > 0 and PREFETCH_FACTOR:
        loader_kwargs["prefetch_factor"] = int(PREFETCH_FACTOR)
    train_loader = DataLoader(
        train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(
        val_dataset, shuffle=False, **loader_kwargs)

    train_start = time.time()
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
        console.print(f"\n[bold]Epoch [{epoch+1}/{EPOCHS}][/bold]")

        model.train()
        running_loss = 0.0
        train_iter = tqdm(
            train_loader,
            desc="Train",
            leave=False,
            dynamic_ncols=True,
        )
        for images, labels in train_iter:
            images = images.to(device, non_blocking=pin_memory)
            labels = labels.to(device, non_blocking=pin_memory)
            optimizer.zero_grad()
            with get_autocast_context(device):
                outputs = model(images)
                loss = criterion(outputs, labels)
            loss_value = loss.item()
            train_iter.set_postfix(loss=f"{loss_value:.4f}")
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running_loss += loss_value * images.size(0)

        epoch_loss = running_loss / len(train_dataset)
        train_iter.close()
        console.print(f"Train loss: [cyan]{epoch_loss:.4f}[/cyan]")
        model.eval()
        correct, total = 0, 0
        miss = []

        with torch.no_grad():
            val_iter = tqdm(
                val_loader,
                desc="Validate",
                leave=False,
                dynamic_ncols=True,
            )
            for images, labels in val_iter:
                images = images.to(device, non_blocking=pin_memory)
                labels = labels.to(device, non_blocking=pin_memory)
                with get_autocast_context(device):
                    outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                val_iter.set_postfix(acc=f"{correct/total:.3f}")
                for true, pred in zip(labels, preds):
                    if pred != true:
                        true_class = val_dataset.classes[true]
                        pred_class = val_dataset.classes[pred]
                        miss.append((true_class, pred_class))
            val_iter.close()

        val_acc = correct / total
        console.print(
            f"Val Accuracy: [green]{val_acc:.4f}[/green] "
            f"(best: {best_val:.4f})")

        if val_acc > best_val:
            best_val = val_acc
            best_state = {
                "state_dict": model.state_dict(),
                "classes": train_dataset.classes,
            }
            print(f"New best checkpoint (val_acc={best_val:.4f})")

        if miss:
            print(f"\nMisclassified samples ({len(miss)} total):")

        error_counts = defaultdict(lambda: defaultdict(int))
        for true_label, pred_label in miss:
            error_counts[true_label][pred_label] += 1
        for true_label, preds in error_counts.items():
            total_errors = sum(preds.values())
            print(f"  {true_label}: {total_errors} errors")
            for pred_label, count in preds.items():
                print(f"    → {pred_label}: {count}")

        if val_acc >= EARLY_STOP_ACC:
            print(f"\nTarget accuracy ({EARLY_STOP_ACC*100:.1f}%) reached!")
            elapsed = format_duration(time.time() - train_start)
            print(f"Saving model and exiting early (elapsed {elapsed})...")
            train_loader = None
            val_loader = None
            if best_state:
                torch.save(best_state, model_path)
            finalize_training(model_path)
            sys.exit(0)

    to_save = best_state if best_state is not None else {
        "state_dict": model.state_dict(),
        "classes": train_dataset.classes,
    }
    torch.save(to_save, model_path)
    print(f"\nModel saved to {model_path} (best val_acc={best_val:.4f})")

    elapsed = format_duration(time.time() - train_start)
    print(f"Training finished. Total time: {elapsed}")
    train_loader = None
    val_loader = None
    finalize_training(model_path)


def finalize_training(model_path: Path):
    output_zip = Path("training_results.zip")
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(model_path)
        model_path.unlink()
        archive_dir(zipf, AUGMENTED_DIR)
        archive_dir(zipf, VAL_DIR)
    print(f"Created zip archive: {output_zip.resolve()}")


def resolve_num_workers(device_type: str) -> int:
    if ENV_NUM_WORKERS is not None:
        return int(ENV_NUM_WORKERS)
    if device_type == "mps":
        return int(DATALOADER_CFG.get("mps_num_workers", 0))
    cfg_value = DATALOADER_CFG.get("num_workers", "auto")
    if isinstance(cfg_value, str) and cfg_value.lower() == "auto":
        return default_num_workers()
    return int(cfg_value)


def archive_dir(zipf: zipfile.ZipFile, target_dir: Path):
    if not target_dir.exists():
        return
    base = target_dir.parent
    for path in target_dir.rglob("*"):
        arcname = Path(base.name) / path.relative_to(base)
        zipf.write(path, arcname)


if __name__ == "__main__":
    main()
