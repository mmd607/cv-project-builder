# Segmentation

Model: LR-ASPP MobileNetV3 (3.2 M parameters), fine-tuned with weighted cross-entropy plus Dice.
It labels pixels by class. It does not separate touching objects of the same class; if they must be counted, use
detection as well.

| Setting | Guidance |
|---|---|
| `image_size` | 384-512. The output grid is 8x coarser, so structures thinner than about 8 px after scaling are lost |
| `batch_size` | 8 at 512 in 6 GB; keep it at 4 or more because of batch-norm |
| `lr` / `epochs` | 0.001 and 40; small sets need many epochs |

Tiny targets in large images: crop around the region first (for example from a detector), or use detection instead.

Read the result: Dice is pooled over the test set, so large objects dominate; look at the median per image too.
`of_those_touched_by_prediction` counts the images where the target was hit at all. Pixel accuracy is not reported,
because predicting only background would score close to 100%.
