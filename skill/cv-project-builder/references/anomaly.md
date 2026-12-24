# Anomaly detection (visual inspection)

Learns what "good" looks like: ResNet18 patch features of good images are stored, and a patch far from all of them is
flagged (the PatchCore idea). No training loop; it takes seconds to minutes.

Use it when defects are rare or of unknown kinds, and the images are controlled: same camera, distance, lighting and
part position. It does poorly when the good images vary a lot (outdoor scenes, random poses). With 100+ labelled
examples of each defect, compare it with detection or segmentation.

| Setting | Guidance |
|---|---|
| `threshold_target` | accepted share of good parts that raise an alarm, e.g. 0.02 |
| `image_size` | 256; 384-512 for small defects. Defects should cover at least about 8 px after scaling |
| `pretrained` | keep `true`; random features are much weaker |

The threshold comes from held-out good images. With 50 of them a 2% rate cannot be resolved (one image is 2%):
collect 200+ before promising a false-alarm rate.

Read the result: `recall_per_defect_type` shows which defects are missed; `false_alarm_rate` should be near the
target. Lighting changes and dust also count as "different": test with images from another day.
