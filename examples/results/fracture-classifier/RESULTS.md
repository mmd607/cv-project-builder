# Results: fracture-classifier

Written by `python -m cvproj report` from the files in `runs/`.

## Data

| Split | Images | Independent groups |
|---|---|---|
| train | 2815 | 260 |
| val | 604 | 58 |
| test | 605 | 56 |

## Training

Best epoch 10 of 16, chosen by validation AUROC (0.923). 11.2 M parameters, 7.2 min on cuda:0.

## Test set

| Measure | Value |
|---|---|
| test images | 605 |
| test groups | 56 |
| accuracy | 0.722 |
| balanced accuracy | 0.773 |
| macro f1 | 0.665 |
| always predict majority accuracy | 0.820 |
| confusion matrix | [[344, 152], [16, 93]] |
| confusion matrix axes | rows = true class, columns = predicted, order = Non_fractured, Fractured |
| accuracy ci95 | 0.671 to 0.777 |
| positive class | Fractured |
| threshold | 0.425 |
| auroc | 0.879 |
| average precision | 0.756 |
| recall | 0.853 |
| specificity | 0.694 |
| precision | 0.380 |
| auroc ci95 | 0.792 to 0.944 |
| recall ci95 | 0.726 to 0.946 |

## Read this before using the model

- **Not for diagnosis.** This is a learning project. It has not been clinically validated.
- 6 or more near-duplicate image pairs carry different labels.
- Results hold for data like the test set. A different camera, site or population needs a new test.
