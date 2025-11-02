from pathlib import Path

# общие CLI-флаги

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
AUG_DIR = DATA_DIR / "augmented_directory"
VAL_DIR = DATA_DIR / "val"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".PNG"}


def add_common_args(parser):
    parser.add_argument("--no-show", action="store_true", help="no GUI")
    parser.add_argument("--save", type=str, default=None, help="save to path")
    return parser
