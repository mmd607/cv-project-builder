# Classification

Model: `resnet18` (11 M parameters), or `mobilenet_v3_small` for small devices. Fine-tuned end to end.

| Setting | Guidance |
|---|---|
| `image_size` | 224 for objects that fill the image; 384-512 when the evidence is small (cracks, fractures) |
| `batch_size` | 32 fits in 6 GB at 384 |
| `positive_class` | with two classes, the one that must not be missed. Always set it |
| `threshold_rule` | `min_recall` or `max_fpr` from the interview; `f1` if they have no preference |
| `hflip` / `vflip` | off when orientation carries meaning |

Images are padded to a square, not stretched. With class imbalance the loss is weighted, so the scores are not
calibrated probabilities. Do not present them as "87% sure".

Read the result: AUROC says how well the classes separate at any threshold; recall and specificity describe the
chosen threshold. Compare accuracy with `always_predict_majority_accuracy`. `min_recall` is met on validation data,
and test recall will differ. `runs/test_predictions.csv` lists every test image: look at the worst errors.
