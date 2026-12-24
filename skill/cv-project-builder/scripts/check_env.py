"""Report what this Python can do. Changes nothing. Run it with the interpreter the project will use."""
import importlib.metadata as md
import shutil
import sys
from pathlib import Path

NEEDED = ["numpy", "pillow", "pyyaml", "scipy", "scikit-learn", "matplotlib", "torch", "torchvision", "opencv-python", "pytest"]
WEIGHTS = {"resnet18-f37072fd.pth": "classification, anomaly (45 MB)",
           "mobilenet_v3_small-047dcff4.pth": "classification, small (10 MB)",
           "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth": "detection, tracking (74 MB)",
           "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth": "detection, more accurate (167 MB)",
           "lraspp_mobilenet_v3_large-d234d4ea.pth": "segmentation (12 MB)"}

print(f"python       {sys.version.split()[0]}  {sys.executable}")
for name in NEEDED:
    try:
        print(f"{name:12} {md.version(name)}")
    except md.PackageNotFoundError:
        print(f"{name:12} MISSING")
print(f"free disk    {shutil.disk_usage(Path.cwd()).free / 1e9:.0f} GB in {Path.cwd()}")
try:
    import torch
except ImportError:
    print("gpu          unknown (torch is not installed)")
else:
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"gpu          {p.name}, {p.total_memory / 1e9:.1f} GB")
    else:
        print("gpu          none visible to torch; training runs on the CPU")
    folder = Path(torch.hub.get_dir()) / "checkpoints"
    for f, use in WEIGHTS.items():
        print(f"weights      {'cached ' if (folder / f).is_file() else 'absent '} {f}: {use}")
