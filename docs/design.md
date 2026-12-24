# Design

**Goal.** A skill for Claude Code and Codex. The user gives a topic and a dataset; the agent interviews
them, picks a structure, states what data is needed, then builds, trains, evaluates and hands over a
usable computer-vision model. Scope: beginner to intermediate projects on one GPU or a CPU.

**Not goals.** State-of-the-art accuracy, distributed training, identity recognition, clinical or
safety-certified use, LLM APIs inside generated projects.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| Written guidance only | Small, but the agent rewrites the training code, and its bugs, every time | no |
| **Tested templates driven by one config file** | The agent edits YAML, not training loops; only fits supported tasks | **chosen** |
| An installable framework | Reusable, but a heavy dependency for a small project | no |

## Decisions

- Generated projects are self-contained: the package `cvproj` is copied in, with only the modules its task needs.
- Models come from torchvision (BSD-3). Ultralytics YOLO is not used because it is AGPL-3.0 and these projects are MIT.
- The tracker (Kalman filter, two-stage matching as in ByteTrack) and the metrics are implemented here and tested by hand-worked cases.
- Splitting is by group (patient, video, part). Near-duplicate images are merged into one group.
- Thresholds are chosen on validation data. The test set is only read by `evaluate`.
- Pretrained weights are never downloaded silently: `train` stops and names the file, URL and size unless `model.allow_download: true`.

## Layout

    skill/cv-project-builder/      the installable skill
      SKILL.md                     workflow and task decision table
      references/                  interview, data formats, one file per task; read when needed
      scripts/new_project.py       copies the template and writes config.yaml
      scripts/check_env.py         reports Python, torch, GPU, disk, cached weights
      assets/template/             the project that gets copied
    tests/                         tests of the skill itself
    install.py                     copies the skill to Claude Code and Codex

## Failure modes the tests must cover

1. The same patient, video or image on both sides of a split.
2. Corrupt, 16-bit, rotated (EXIF) or non-ASCII-path images.
3. Labels that do not match the images: unknown classes, boxes outside the image, missing files.
4. Datasets too small to split: fail with a clear message instead of reporting an empty test set.
5. Config typos: unknown keys are an error, not ignored.
