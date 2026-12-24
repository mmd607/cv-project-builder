# Results: bearing-inspection

Written by `python -m cvproj report` from the files in `runs/`.

## Data

| Split | Images | Independent groups |
|---|---|---|
| train | 600 | 600 |
| val | 200 | 200 |
| test | 500 | 500 |

## Test set

| Measure | Value |
|---|---|
| test images | 500 |
| test good | 200 |
| test defects | 300 |
| threshold | 1.376 |
| target false alarm rate | 0.020 |
| false alarm rate | 0.025 |
| recall per defect type: debris | 1.000 |
| recall per defect type: dent | 0.800 |
| recall per defect type: missing ball | 1.000 |
| recall per defect type: rust | 0.950 |
| recall per defect type: scratch | 0.867 |
| image auroc | 0.984 |
| image auroc ci95 | 0.973 to 0.993 |
| recall | 0.923 |
| pixel auroc | 0.996 |

## Read this before using the model

- No patient, video or part id was available. Near-duplicate images were kept together, but images of the same subject may still be in both training and test data, which inflates results.
- Results hold for data like the test set. A different camera, site or population needs a new test.
