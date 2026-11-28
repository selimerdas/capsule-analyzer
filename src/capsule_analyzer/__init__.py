"""capsule-analyzer: size and sphericity of capsules photographed on graph paper."""

__version__ = "0.1.1"

from .core import Result, analyze_image, load_image  # noqa: E402,F401
from .scale import ScaleModel, detect_scale  # noqa: E402,F401
from .segment import SegParams, segment  # noqa: E402,F401
