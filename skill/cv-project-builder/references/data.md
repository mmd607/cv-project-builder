# Data: what to ask for, and accepted formats

## Amounts for fine-tuning a pretrained model
Rules of thumb, not guarantees. Visually subtle targets need more.

| Task | Try-out | Reasonable | Must include |
|---|---|---|---|
| classification | 100 per class | 500+ per class | the confusing cases |
| detection | 100 boxes per class | 1000+ per class, from many scenes | images without any object |
| segmentation | 50 masks | 300+ masks | empty images, with empty masks |
| tracking | 100+ frames from 5+ videos | 500+ frames from 20+ videos | one labelled video for testing |
| anomaly | 60 good images | 300+ good images | some defects, for testing only |

More independent subjects are worth more than more images of the same subject.
Free labelling tools: CVAT, Label Studio, labelme. Export as COCO.

## Formats

| `data.format` | Layout | Notes |
|---|---|---|
| `folder` | `root/<class>/image.jpg` | classes come from the folder names |
| `csv` | table with columns `image,label` and optional `group` | paths relative to `images` |
| `coco` | one json + image folder | detection uses boxes, segmentation uses polygons; no RLE |
| `yolo` | `.txt` with the image's name, `class cx cy w h` | `classes` required, in label order; an image without a file counts as empty |
| `voc` | one `.xml` per image | |
| `masks` | image folder + mask folder, same names | 0 = background, 1.. = classes; with one class any non-zero value counts |
| `anomaly` | `images/good/`, `images/<defect type>/` | optional `masks/<defect type>/<name>.png` |

Video frames: extract them into `frames/<video>_<n>.jpg` and set `group_regex: '(video\d+)_'`, so that frames of
one video are never in both training and test data.

Another layout? Write a small one-off script that converts it to one of these. Do not change the originals.

## Groups
- `group_regex`: the first capture group, matched against the image path relative to `images`, is the id.
- `group_csv`: table with columns `image,group`.
- Neither available: near-duplicates are still kept together, but other leakage cannot be excluded. Files are often
  numbered in the order of acquisition; grouping blocks of consecutive numbers (`'IMG(\d{6})\d'` = blocks of ten)
  is a useful partial fix. Mention it in the README.
- `near_duplicate_distance`: 0-256 bits, default 10; 0 (exact copies only) when groups are given or for anomaly.
  With a fixed camera every image looks alike: keep 0 and provide groups.

## Always check
Licence and permitted use; how labels were made; whether class and source are mixed up (all "defect" photos from
another camera teach the model to recognise the camera).
