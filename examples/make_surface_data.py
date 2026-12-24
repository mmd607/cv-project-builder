"""Write surface images with five defect types, made by the visual-inspection-ai project, as an anomaly dataset.

    python make_surface_data.py <visual-inspection-ai>/src <project>/data
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main(source: Path, out: Path):
    sys.path.insert(0, str(source))
    sys.dont_write_bytecode = True
    from vinspect.data import make_dataset
    for rate, n, seed in ((0.0, 1500, 1), (1.0, 500, 2)):
        d = make_dataset(n, rate, seed=seed)
        for i, (x, m, k) in enumerate(zip(d.images if hasattr(d, "images") else d.x, d.masks, d.kinds)):
            kind = "good" if k == "none" else k
            for folder, a in (("images", x[0]), ("masks", m[0])):
                if folder == "masks" and kind == "good":
                    continue
                f = out / folder / kind / f"{i:04d}.png"
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(f)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
