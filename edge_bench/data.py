"""Load benchmark images from NPZ."""
import numpy as np


def load_images(path):
    """Return (x, labels). uint8 `x` is scaled to [0, 1]; float32 `x` is used as it is."""
    with np.load(path, allow_pickle=False) as data:
        x = data["x"]
        labels = data["labels"].copy() if "labels" in data else None
    if x.dtype == np.uint8:
        x = x.astype(np.float32)/255
    if x.dtype != np.float32 or x.ndim != 4 or not x.size or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty NCHW tensor: uint8, or finite float32")
    return np.ascontiguousarray(x), labels
