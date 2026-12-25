<p align="center"><img src="docs/banner.svg" width="100%" alt="CV Project Builder"></p>

# CV Project Builder: a skill for Claude Code and Codex

[![tests](https://github.com/mmd607/cv-project-builder/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/cv-project-builder/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-2f7a54)

[Install](#install) · [What happens](#what-happens) · [Measured results](#measured-results) · [What was and was not tested](#what-was-and-was-not-tested)

Give a coding agent a topic and a dataset ("find fractures in these X-rays", "count the parts on this belt"). With this
skill it interviews you, picks a suitable structure, says exactly what data is needed, and then builds, trains, evaluates
and hands over a usable computer-vision model. It is meant for beginner-to-intermediate projects on one GPU, not for
research-grade systems.

The agent does not write training loops from scratch each time. It copies a tested template and fills in one config file.

![Belt tracking on an unseen synthetic video](docs/images/belt.jpg)

| Task | Example | Model | Labels needed |
|---|---|---|---|
| Classification | fractured or not | ResNet18 | class per image |
| Detection | where is the fracture, the part | Faster R-CNN MobileNetV3 | boxes |
| Segmentation | outline of a defect | LR-ASPP MobileNetV3 | masks or polygons |
| Tracking and counting | cars, faces, conveyor belt | detector + Kalman tracker with two-stage matching | boxes, or none for COCO classes |
| Anomaly detection | inspection with good samples only | memory of ResNet18 patch features | good images |

## Install

```bash
git clone https://github.com/mmd607/cv-project-builder.git
cd cv-project-builder
python install.py                    # Claude Code (~/.claude/skills) and Codex (~/.codex/skills)
python install.py --target codex     # only one of them
python install.py --project my-repo  # into one repository: .claude/skills and .agents/skills
```

Start a new session and describe the project, for example: *"I have 800 photos of bearings, some rusty. Build me a model
that finds the bad ones."* To call it by name, use `/cv-project-builder` in Claude Code or `$cv-project-builder` in Codex.

## What happens

1. **Interview:** the decision the model supports, the data, the more expensive mistake, speed, who may see it.
2. **Plan:** task, model, required data, and every download with its size and source. Nothing starts before you agree.
3. **Data check:** corrupt files, labels that do not match, duplicates, class balance.
4. **Split by group:** images of one patient, video or part never end up in both training and test data.
5. **Train, evaluate, report:** thresholds come from validation data, the test set is used once, intervals are included.
6. **Hand-over:** a self-contained project with the model, prediction commands, tests, CI and a README.

## Measured results

Seven projects were made with the templates and run from raw data to a report on a laptop RTX 4050 (6 GB). Configs and full
numbers are in [examples/results](examples/results). Brackets are 95% bootstrap intervals over independent groups.

### Real X-rays: FracAtlas (4,083 images)

| Project | Test set | Result |
|---|---|---|
| Classification | 605 images | AUROC **0.879** [0.792, 0.944]; recall 0.853 [0.726, 0.946], specificity 0.694 |
| Detection | 603 images, 131 fractures | AP50 **0.278** [0.167, 0.403]; precision 0.479, recall 0.260 at the chosen threshold |
| Segmentation | 108 images, all with a fracture | Dice **0.434** [0.210, 0.666]; the prediction touches the fracture in 75 of 108 |

**These models are not for diagnosis.** They are baselines, and weak ones for finding the exact location:
the detector misses about three of four fractures. Training took 7 minutes for classification and 38 minutes for
detection. What the data does not allow, and what the checks found:

- FracAtlas has no patient id, so a patient-level split is impossible. Blocks of ten consecutive file numbers and
  near-duplicate images were kept together. Some patients may still be on both sides, which would inflate the numbers.
- The check found 59 truncated files, all in the non-fractured class, and two images filed under both classes. They were
  excluded (for the two, the copy that contradicts the dataset's own table).
- Image size alone predicts the label with AUROC 0.62, so part of the classifier's score may come from the source of the image.
- The classifier's accuracy (0.722) is lower than always answering "not fractured" (0.820). The threshold was set for
  90% recall on validation data, which costs many false alarms.

### Synthetic conveyor belt (exact ground truth)

Trained on 170 labelled frames, tested on a separate 1,500-frame video with overlapping parts and a post that hides them.

| Measure | Value |
|---|---|
| Parts that crossed the line, true / counted | 61 / **62** |
| MOTA / IDF1 | 0.953 / 0.975 |
| Identity switches | 12 |
| Number of tracks for 66 parts | 106 |
| Speed at 640 px, without video reading and writing | 30 frames/s |

Count with a line, not with the number of tracks: the post splits many parts into two tracks. Real belts are harder.

### Anomaly detection: where it works and where it does not

![Synthetic bearings and the regions that were flagged](docs/images/bearing.png)

| Synthetic data | Image AUROC | Defects found | False alarms (target 2%) |
|---|---|---|---|
| Bearings, fixed camera | **0.984** [0.973, 0.993] | 92% | 2.5% |
| Textures with random direction and scale | **0.581** [0.541, 0.620] | 9% | 1.0% |

The method compares a part with stored good parts, so it needs controlled images. If good images vary freely it is nearly
useless, and the skill says so before choosing it.

### Traffic video (no labels, looked at only)

600 frames of a street clip with the COCO detector as it is. There is no ground truth, so no accuracy is claimed. By eye,
rickshaws are labelled truck, car or motorcycle, because COCO has no such class, and a building was tracked as a car.
Such footage needs its own labelled frames.

## What was and was not tested

| | Status |
|---|---|
| Template and skill tests | 44 pass locally on Windows, Python 3.13; the created project's tests also on CPU |
| All five tasks from data to report | done, see above |
| Claude Code | installed; a running session listed and loaded the skill. No complete interview-to-model run by a fresh session yet |
| Codex | the official skill validator passes, and Codex CLI 0.167 includes the skill in the prompt it builds. **No live Codex run:** the account's usage limit was reached |
| CI on Linux, Python 3.10 and 3.12, CPU | runs on every push; the badge at the top shows the current state |
| Face tracking, `fasterrcnn_resnet50`, `mobilenet_v3_small` | not run |
| Results against other libraries | not compared |

The projects above were configured by the author of the skill, not by an agent that saw it for the first time.

## Tests

```bash
python -m pytest -q tests                                              # the skill: metadata, links, project creation, install
cd skill/cv-project-builder/assets/template && python -m pytest -q     # the code that is copied into projects
```

They run on generated images without any download. Eleven bugs were planted in the splitting, metrics, tracking and data
code; nine were caught at first, tests were added for the other two, and those are now caught as well.

## Licence

MIT. Models and weights come from torchvision (BSD-3). Ultralytics YOLO is not used, because it is AGPL-3.0.
Datasets keep their own licences and are not included. The design is described in [docs/design.md](docs/design.md).
