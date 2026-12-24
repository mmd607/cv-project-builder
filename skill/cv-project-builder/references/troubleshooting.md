# When something looks wrong

| Sign | Likely cause | Do |
|---|---|---|
| Test score near perfect on a hard problem | leakage, or class mixed up with source (camera, border, marker) | check groups; look at the images; compare image sizes and brightness between classes |
| Validation good, test much worse | tiny splits, or thresholds tuned on few images | read the interval; gather more independent groups |
| AUROC near 0.5, or AP near 0 | labels misaligned, wrong class order, target too small after scaling | run `preview`; check `classes`; raise `image_size` |
| Loss is not finite | learning rate too high | `lr` / 3, or `amp: false` |
| Training loss falls, validation does not | too little variety | stop early, add data; do not just train longer |
| CUDA out of memory | batch or image too large | halve `batch_size` first, then `image_size` |
| "cannot be split without leakage" | one group dominates, or a fixed camera makes all images near-duplicates | add videos/patients; `near_duplicate_distance: 0` with proper groups |
| Every image flagged by `size_mismatch` | labels were made on resized or rotated copies | get the matching images; do not rescale by guess |
| First epoch is slow | scaled copies are being written to `runs/cache` | normal; later epochs are fast |
| Loading stays slow | decoding on one core | `train.workers: 4` |
| `weights are not on this machine` | no approved download yet | ask, then `allow_download: true` |
| Tracks change their number often | missed detections, or a low frame rate | lower `high`, raise `max_age`, lower `iou`; improve the detector first |

After changing the data, `classes`, `exclude` or groups: `split --force`, then train and evaluate again. Old numbers
no longer apply.
