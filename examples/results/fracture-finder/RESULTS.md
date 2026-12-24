# Results: fracture-finder

Written by `python -m cvproj report` from the files in `runs/`.

## Data

| Split | Images | Independent groups |
|---|---|---|
| train | 2816 | 260 |
| val | 605 | 57 |
| test | 603 | 57 |

## Training

Best epoch 10 of 15, chosen by validation AP50 (0.357). 18.9 M parameters, 37.7 min on cuda:0.

## Test set

| Measure | Value |
|---|---|
| test images | 603 |
| test groups | 57 |
| test boxes | 131 |
| ap50 | 0.278 |
| ap50 ci95 | 0.167 to 0.403 |
| ap50 95 | 0.083 |
| ap50 per class: fractured | 0.278 |
| score threshold | 0.400 |
| at threshold iou50: tp | 34 |
| at threshold iou50: fp | 37 |
| at threshold iou50: fn | 97 |
| at threshold iou50: precision | 0.479 |
| at threshold iou50: recall | 0.260 |
| at threshold iou50: f1 | 0.337 |
| at threshold iou50: false alarm rate on empty images | 0.012 |

## Read this before using the model

- **Not for diagnosis.** This is a learning project. It has not been clinically validated.
- Results hold for data like the test set. A different camera, site or population needs a new test.
