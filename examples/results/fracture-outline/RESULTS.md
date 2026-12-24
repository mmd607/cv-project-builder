# Results: fracture-outline

Written by `python -m cvproj report` from the files in `runs/`.

## Data

| Split | Images | Independent groups |
|---|---|---|
| train | 503 | 140 |
| val | 108 | 31 |
| test | 108 | 30 |

## Training

Best epoch 21 of 31, chosen by validation foreground Dice (0.606). 3.2 M parameters, 5.6 min on cuda:0.

## Test set

| Measure | Value |
|---|---|
| test images | 108 |
| test groups | 30 |
| dice per class: fractured | 0.434 |
| iou per class: fractured | 0.277 |
| mean dice | 0.434 |
| mean dice ci95 | 0.210 to 0.666 |
| median dice of images with foreground | 0.456 |
| images with foreground | 108 |
| of those touched by prediction | 75 |
| empty images with false foreground | 0 |
| empty images | 0 |

## Read this before using the model

- **Not for diagnosis.** This is a learning project. It has not been clinically validated.
- Results hold for data like the test set. A different camera, site or population needs a new test.
