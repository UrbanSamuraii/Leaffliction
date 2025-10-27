from pathlib import Path

# общие CLI-флаги

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
AUG_DIR = DATA_DIR / "train_augmented"
VAL_DIR = DATA_DIR / "val"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "leaf_classifier_cpu.pth"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".PNG"}


def add_common_args(parser):
    parser.add_argument("--no-show", action="store_true", help="disable GUI windows")
    parser.add_argument("--save", type=str, default=None, help="save output to path/dir")
    return parser
