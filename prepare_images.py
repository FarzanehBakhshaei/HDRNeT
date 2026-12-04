import numpy as np
import tifffile
from change_color_space import PROPHOTO_TO_SRGB

def load_expert(path: str) -> np.ndarray:
    """Expert C"""

