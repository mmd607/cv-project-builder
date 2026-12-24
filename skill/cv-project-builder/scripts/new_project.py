"""Create a self-contained project folder: python new_project.py --task detection --name bolt-finder --out ./bolt-finder"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SHARED = ["LICENSE", "__init__.py", "__main__.py", "cli.py", "config.py", "data.py", "split.py", "check.py", "metrics.py",
          "preview.py", "report.py", "tasks/__init__.py", "tasks/common.py"]
EXTRA = {"classification": ["tasks/classification.py"], "detection": ["tasks/detection.py"],
         "segmentation": ["tasks/segmentation.py"], "anomaly": ["tasks/anomaly.py"],
         "tracking": ["tasks/detection.py", "track.py", "video.py"]}
TESTS = ["conftest.py", "synth.py", "test_core.py", "test_pipeline.py"]

README = """# {name}

<!-- One paragraph: the question this project answers, for whom, and on which data. -->

## Results

<!-- Copy the main numbers from RESULTS.md, with their intervals and the caveats. Only measured numbers. -->

## Data

<!-- Source, licence, size, labels, how to obtain it. The data is not part of this repository. -->

## Run it

```bash
pip install -r requirements.txt
python -m cvproj check        # find corrupt files, bad labels and duplicates
python -m cvproj preview      # runs/labels_preview.png: do the labels match the images?
python -m cvproj split        # splits.csv, without the same subject on both sides
python -m cvproj train
python -m cvproj evaluate
python -m cvproj report       # writes RESULTS.md
python -m cvproj {use}
python -m pytest -q
```

All settings are in `config.yaml`.

## Limits

<!-- What was not tested. Where the model should not be used. -->
"""


def create(task: str, name: str, out: Path) -> Path:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose another folder")
    template = ASSETS / "template"
    for rel in SHARED + EXTRA[task]:
        (out / "cvproj" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(template / "cvproj" / rel, out / "cvproj" / rel)
    (out / "tests").mkdir()
    for rel in TESTS + (["test_track.py"] if task == "tracking" else []):
        shutil.copyfile(template / "tests" / rel, out / "tests" / rel)
    (out / ".github" / "workflows").mkdir(parents=True)
    shutil.copyfile(template / "workflows" / "tests.yml", out / ".github" / "workflows" / "tests.yml")
    shutil.copyfile(template / "gitignore.txt", out / ".gitignore")
    reqs = (template / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if task != "tracking":
        reqs = [r for r in reqs if not r.startswith("opencv")]
    (out / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")
    config = (ASSETS / "configs" / f"{task}.yaml").read_text(encoding="utf-8").replace("{name}", name, 1)
    (out / "config.yaml").write_text(config, encoding="utf-8")
    use = "track video.mp4" if task == "tracking" else "predict path/to/image_or_folder"
    (out / "README.md").write_text(README.format(name=name, use=use), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=sorted(EXTRA))
    ap.add_argument("--name", required=True, help="lower-case letters, digits and hyphens")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", a.name):
        ap.error("--name must use lower-case letters, digits and hyphens")
    try:
        out = create(a.task, a.name, a.out)
    except FileExistsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"created {out.resolve()}\nnext: put the data in place, edit config.yaml, then `python -m cvproj check`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
