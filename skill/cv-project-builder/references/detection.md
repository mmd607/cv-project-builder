# Detection

Model: `fasterrcnn_mobilenet` (19 M parameters, COCO AP 32.8), or `fasterrcnn_resnet50` (43 M, COCO AP 46.7, slower,
167 MB of weights, untested in this skill's own runs). Both are BSD-3 from torchvision. Newer detectors are more
accurate; these are chosen for licence, few dependencies and stable training on small data.

| Setting | Guidance |
|---|---|
| `image_size` | longest side. Objects should be at least about 16 px after scaling; raise it to 800-1024 for small ones |
| `batch_size` | 8 at 640-800 in 6 GB with mobilenet; about 2 with resnet50 |
| `lr` | 0.0003; use 0.0001 if the loss becomes unstable |
| `score_threshold` | leave empty: chosen on validation data by F1. Set it if one kind of error matters more |

Keep images without objects in the dataset; they teach the model to stay silent.

Read the result: AP50 is the main number for "found at roughly the right place". AP50-95 also rewards tight boxes.
`at_threshold_iou50` describes real use: precision, recall and the share of empty images with a false alarm.
Loosely defined objects (fractures, stains) have vague borders, so AP50-95 will be low even when the location is right.

Subtle targets are hard for this model: on 4,000 X-rays with 924 small fractures it reached AP50 0.28 (interval 0.17 to
0.40) after 38 minutes on a 6 GB GPU. If only yes/no is needed, classification did much better on the same images.
