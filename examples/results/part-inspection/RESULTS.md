# Results: part-inspection

Written by `python -m cvproj report` from the files in `runs/`.

## Data

| Split | Images | Independent groups |
|---|---|---|
| train | 900 | 900 |
| val | 300 | 300 |
| test | 800 | 800 |

## Test set

| Measure | Value |
|---|---|
| test images | 800 |
| test good | 300 |
| test defects | 500 |
| threshold | 3.221 |
| target false alarm rate | 0.020 |
| false alarm rate | 0.010 |
| recall per defect type: contamination | 0.000 |
| recall per defect type: crack | 0.011 |
| recall per defect type: hole | 0.416 |
| recall per defect type: scratch | 0.019 |
| recall per defect type: stain | 0.000 |
| image auroc | 0.581 |
| image auroc ci95 | 0.541 to 0.620 |
| recall | 0.090 |
| pixel auroc | 0.752 |

## Read this before using the model

- No patient, video or part id was available. Near-duplicate images were kept together, but images of the same subject may still be in both training and test data, which inflates results.
- Results hold for data like the test set. A different camera, site or population needs a new test.
