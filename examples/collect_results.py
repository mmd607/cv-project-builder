"""Copy config, metrics and report of the trial runs into examples/results, without local paths."""
import csv
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

runs, out = Path(sys.argv[1]), Path(__file__).parent / "results"
for p in sorted(runs.iterdir()):
    metrics = p / "runs" / "metrics.json"
    if not metrics.is_file():
        metrics = p / "runs" / "tracking" / "summary.json"
    if not (p / "config.yaml").is_file() or not metrics.is_file():
        continue
    d = out / p.name
    d.mkdir(parents=True, exist_ok=True)
    text = (p / "config.yaml").read_text(encoding="utf-8")
    text = re.sub(r"[A-Z]:/[^\n\"]*/(FracAtlas|input\.mp4)", r"path/to/\1", text)
    (d / "config.yaml").write_text(text, encoding="utf-8")
    shutil.copyfile(metrics, d / "metrics.json")
    if (p / "runs" / "train.json").is_file():
        shutil.copyfile(p / "runs" / "train.json", d / "train.json")
    if (p / "RESULTS.md").is_file():
        shutil.copyfile(p / "RESULTS.md", d / "RESULTS.md")
    if (p / "splits.csv").is_file():
        with open(p / "splits.csv", newline="", encoding="utf-8") as f:
            (d / "split_sizes.json").write_text(json.dumps(Counter(r["split"] for r in csv.DictReader(f))))
    print(p.name)
