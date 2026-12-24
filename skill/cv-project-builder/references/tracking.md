# Tracking and counting

A detector runs on every frame. A Kalman-filter tracker with two-stage matching (the ByteTrack idea) links the boxes,
and lines count crossings. It uses position only, no appearance.

**Everyday objects** (car, truck, bus, person, bicycle ...): `data.format: null` and
`model.coco_classes: [car, truck, bus]`. `train` then only stores the pretrained detector. Its accuracy on the user's
footage is unknown until some frames are labelled; say so.

**Own objects** (parts on a belt): label frames from many videos, train as in [detection.md](detection.md), and group
by video.

COCO has no class for rickshaws, tuk-tuks, vans, forklifts or most industrial parts. Look at a few frames of the
video before promising a count.

**Faces:** COCO has no face class, so faces need labelled boxes. Tracking gives anonymous numbers, not identities.
A person who leaves and returns gets a new number.

| Setting | Guidance |
|---|---|
| `lines` | `[[[x1, y1], [x2, y2]]]` in pixels of the video. Save a frame, look at it, then place the line where objects are clearly visible and apart |
| `high` / `low` | lower `high` if objects are missed, raise it if ghosts appear |
| `max_age` | frames an object may be hidden; about 1-2 seconds of frames |
| `iou` | lower it (0.1) for fast motion or a low frame rate; objects must overlap between frames to be linked |

Commands: `python -m cvproj track video.mp4` writes `annotated.mp4`, `tracks.csv` and `summary.json`. Use
`--max-frames 300` for a first look. `forward` and `backward` are the two sides of the line: check which is which
in the annotated video and name them in the README.

Measuring: `track.ground_truth` (csv `frame,id,x,y,w,h[,class]`, frames from 1) gives MOTA, IDF1, identity switches
and the true against the predicted count. Without it, count a minute by hand at least and report both numbers.
Tune on one video and test on another. The number of tracks is not the number of objects: use the line counts.

Speed: about 30 frames per second was measured at `image_size: 640` on an RTX 4050 laptop GPU. `frames_per_second`
in the output does not include reading and writing the video.
