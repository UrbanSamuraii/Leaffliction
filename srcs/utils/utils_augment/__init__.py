from .base import AugOp, _sample_tail, _is_visibly_different
from .flip import Flip
from .rotate import Rotate
from .shear import Shear
from .skew import Skew
from .crop import Crop
from .distortion import Distortion

# DEFAULT_SUBJECT_OPS: List[AugOp] = [
#     Flip(), Rotate(), Skew(), Shear(), Crop(), Distortion()
# ]

DEFAULT_SUBJECT_OPS = [
    Flip(), Rotate(), Skew(), Shear(), Crop(), Distortion()
]

__all__ = [
    "AugOp", "_sample_tail", "_is_visibly_different",
    "Flip", "Rotate", "Shear", "Skew", "Crop", "Distortion",
    "DEFAULT_SUBJECT_OPS",
]
