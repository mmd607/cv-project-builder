---
name: cv-project-builder
description: Build a complete beginner-to-intermediate computer vision project from a topic and a dataset - interview the user, choose the structure, check the data, train, evaluate and hand over a usable model. Use when the user wants to classify, detect, segment, track or count things in images or video, or find visual defects (X-ray fractures, cars, faces, conveyor belts, industrial parts). Not for LLM apps, face identification, or research-grade custom architectures.
---

# CV project builder

Turn a topic and a dataset into a trained, honestly measured model. The training code already exists and is
tested: copy it with `scripts/new_project.py` and drive it with `config.yaml`. Do not rewrite training loops,
metrics or splitting. Talk to the user in their language; write code and README in English unless they ask otherwise.

Paths below are relative to this skill's folder.

## Workflow

### 1. Interview
Read [references/interview.md](references/interview.md). Ask only what the request and the files do not already
answer. Look at the data first if a path was given.

### 2. Choose the task

| The user needs | Task | Labels needed | Read |
|---|---|---|---|
| One answer for the whole image | classification | class per image | [classification](references/classification.md) |
| Where things are, or how many in one image | detection | boxes | [detection](references/detection.md) |
| Exact outline or area | segmentation | masks or polygons | [segmentation](references/segmentation.md) |
| Follow or count things through a video | tracking | boxes on frames, or none for COCO classes | [tracking](references/tracking.md) |
| Spot anything unusual, with few or no defect examples | anomaly | only "good" images | [anomaly](references/anomaly.md) |

Take the simplest task that answers the question. "Is there a fracture?" is classification; "where?" is
detection. Read only the file of the chosen task.

### 3. State the plan and get a yes
In one short message: the task and why, the model, the data required (type, labels, format, amount - see
[references/data.md](references/data.md)), what will be measured, known limits, and every download with its
file, source, size and licence. Wait for approval. Never download data or weights without it.

If the data does not exist yet, say exactly what to collect or label and stop there. Do not invent data, and do
not swap in a synthetic set unless the user agrees and the README says so.

### 4. Create the project
```bash
python <skill>/scripts/check_env.py
python <skill>/scripts/new_project.py --task <task> --name <name> --out <folder>
```
Run `check_env.py` with the interpreter the project will use. If packages are missing, make a virtual environment
in the project; do not change an environment that belongs to something else. For an NVIDIA GPU install torch from
the CUDA index given on pytorch.org, otherwise pip may install a CPU build. Then fill in `config.yaml`. Its paths
are relative to the project folder, and unknown keys are rejected.

### 5. Run it, reading each output before going on
```bash
python -m cvproj check      # exit 1: fix or exclude the listed files; tell the user what was excluded
python -m cvproj preview    # open runs/labels_preview.png: do the labels match the images?
python -m cvproj split      # look at the group count and the classes in each split
python -m cvproj train      # try 1 epoch first to learn the time per epoch; run long jobs in the background
python -m cvproj evaluate
python -m cvproj report     # RESULTS.md
python -m pytest -q
```
Do not start the long run before you have looked at the preview.
If a result looks wrong, or too good, read [references/troubleshooting.md](references/troubleshooting.md).

### 6. Hand over
- Look at predictions on test images yourself (`predict`, or `track` for video), including failures.
- Fill in `README.md`: question, data source and licence, results with intervals, how to run, limits.
- Tell the user what works, what was measured and on how many images, what was not tested, and the one command to
  use the model. The model is `runs/best.pt` together with `cvproj/`.

## Rules

- **Independent groups.** Images of one patient, video, part or session go to one split. Ask for the id and set
  `data.group_regex` or `data.group_csv`. If there is no id, say that results may be inflated.
- **The test set is for the end.** Choose models, thresholds and settings on validation data. If you change
  something because of a test result, say so in the README.
- **Only measured numbers.** Report the interval and the trivial baseline too. A weak result is a result.
- **Medical topics:** set `medical: true`, and keep the "not for diagnosis" note in the README.
- **People:** tracking or counting faces is supported; recognising who someone is, is not. Ask whether the people
  filmed agreed and who may see the output.
- **Licences:** the template uses torchvision (BSD-3). Ultralytics YOLO is AGPL-3.0; do not add it to a project
  under MIT or a closed licence without the user's explicit decision. Check the dataset's licence as well.
- **Existing files are the user's.** Do not delete or change the dataset. `new_project.py` refuses a non-empty folder.
- Publish nothing unless asked.
