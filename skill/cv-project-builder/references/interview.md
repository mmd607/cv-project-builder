# Interview

Goal: enough facts to pick a task, a data plan and a success measure. Two or three short rounds, at most four
questions in each, in the user's language. If the tool offers a question dialog, use it. Offer your recommended
answer, and accept "you decide": then choose, and state the choice in the plan.

Skip whatever is already known from the request, from the files, or from `check_env.py`.

## Round 1: what for
1. What decision will the output support, and who uses it? (coursework, portfolio, a real line or clinic)
2. What goes in: single photos, a video file, or a live camera?
3. What should come out: a label, a box, an outline, a count, an alarm?
4. Which mistake is worse: missing one, or a false alarm? How many false alarms are acceptable?

## Round 2: the data
5. Is there a dataset already? Path or link, and its licence.
6. What are the classes, in their words? What would be a confusing case?
7. How is it labelled, and by whom? Roughly how many examples of the rarest class?
8. Does one patient, part, video or session appear in several images? Where is that id: file name, folder, table?
9. Will real use look like the dataset: same camera, lighting, distance, kind of people or parts?

## Round 3: limits (only what is still open)
10. Where will it run (this GPU, a CPU, a small device), and how fast must it be?
11. Where should the project go, what is it called, is it public, and under which licence?
12. For video: where should things be counted, and which direction is "in"?
13. For medical topics or people: may this data be used, and shared, this way?

## What the answers change

| Answer | Effect |
|---|---|
| Missing one is worse | `threshold_rule: min_recall` with their target |
| False alarms are worse | `threshold_rule: max_fpr` with their target |
| Hardly any defect examples, many good ones | anomaly instead of detection |
| Class labels only, but they want a location | they must draw boxes, or accept classification |
| Everyday objects (car, person, dog, bottle ...) in video | tracking with `coco_classes`, no training |
| Several images per subject | `group_regex` or `group_csv` |
| Fewer than about 100 of the rarest class | warn first; collect more, merge classes, or call it a trial |
| CPU only | smaller `image_size` and fewer epochs; classification and anomaly are comfortable, detection is slow |
| Text or left/right matters in the image | `hflip: false` |

End with a brief of five lines or fewer (goal, input to output, data, success measure, constraints) and ask
whether it is right. Then continue with step 2 of the workflow.
