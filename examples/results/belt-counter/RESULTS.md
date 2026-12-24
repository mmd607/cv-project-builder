# Results: belt-counter

Written by `python -m cvproj report` from the files in `runs/`.

## Data

| Split | Images | Independent groups |
|---|---|---|
| train | 170 | 17 |
| val | 40 | 4 |
| test | 30 | 3 |

## Training

Best epoch 9 of 12, chosen by validation AP50 (1.000). 18.9 M parameters, 1.6 min on cuda:0.

## Test set

| Measure | Value |
|---|---|
| detection: test images | 30 |
| detection: test groups | 3 |
| detection: test boxes | 143 |
| detection: ap50 | 1.000 |
| detection: ap50 ci95 | 1.000 to 1.000 |
| detection: ap50 95 | 0.920 |
| detection: ap50 per class: washer | 1.000 |
| detection: ap50 per class: bolt | 1.000 |
| detection: score threshold | 0.500 |
| detection: at threshold iou50: tp | 143 |
| detection: at threshold iou50: fp | 2 |
| detection: at threshold iou50: fn | 0 |
| detection: at threshold iou50: precision | 0.986 |
| detection: at threshold iou50: recall | 1.000 |
| detection: at threshold iou50: f1 | 0.993 |
| detection: at threshold iou50: false alarm rate on empty images | not measured |
| tracking: mota | 0.953 |
| tracking: idf1 | 0.975 |
| tracking: id switches | 12 |
| tracking: false positives | 259 |
| tracking: misses | 217 |
| tracking: true objects | 66 |
| tracking: predicted tracks | 106 |
| tracking: true line counts | [{'forward': 0, 'backward': 61, 'by_class': {'bolt': 27, 'washer': 34}}] |
| tracking: predicted line counts | [{'forward': 0, 'backward': 62, 'by_class': {'bolt': 28, 'washer': 34}}] |
| tracking: frames | 1500 |
| tracking: frames per second | 29.700 |

## Read this before using the model

- The test set has only 30 images, so the intervals are wide.
- Results hold for data like the test set. A different camera, site or population needs a new test.
