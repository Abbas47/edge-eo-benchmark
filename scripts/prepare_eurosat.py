"""Pack EuroSAT RGB images into two NPZ files (uint8 NCHW `x`, integer `labels`).

Any folder laid out as {train,test}/<ClassName>/*.jpg works. The split used here:

  git clone --depth 1 https://github.com/MuhammedM294/EuroSat
  pip install pillow
  python scripts/prepare_eurosat.py --images EuroSat/dataset_rgb --output data/eurosat
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        files = [(f, i) for i, c in enumerate(CLASSES) for f in sorted((a.images / split / c).glob("*.jpg"))]
        x = np.stack([np.asarray(Image.open(f).convert("RGB")) for f, _ in files]).transpose(0, 3, 1, 2)
        labels = np.array([i for _, i in files], dtype=np.int64)
        np.savez(a.output / f"{split}.npz", x=x, labels=labels, classes=np.array(CLASSES))
        print(split, x.shape, np.bincount(labels).tolist())
