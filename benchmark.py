"""Evaluate fixed prompts at weight 0.5. Labels never enter the index."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from search import (
    CASES,
    build_index,
    encode_images,
    load_model,
    measure,
    sample,
    search,
)

# COCO category order used by the YOLO annotations in COCO128.
NAMES = [
    "people",
    "a bicycle",
    "a car",
    "a motorcycle",
    "an airplane",
    "a bus",
    "a train",
    "a truck",
    "a boat",
    "a traffic light",
    "a fire hydrant",
    "a stop sign",
    "a parking meter",
    "a bench",
    "a bird",
    "a cat",
    "a dog",
    "a horse",
    "a sheep",
    "a cow",
    "an elephant",
    "a bear",
    "a zebra",
    "a giraffe",
    "a backpack",
    "an umbrella",
    "a handbag",
    "a tie",
    "a suitcase",
    "a frisbee",
    "skis",
    "a snowboard",
    "a sports ball",
    "a kite",
    "a baseball bat",
    "a baseball glove",
    "a skateboard",
    "a surfboard",
    "a tennis racket",
    "a bottle",
    "a wine glass",
    "a cup",
    "a fork",
    "a knife",
    "a spoon",
    "a bowl",
    "a banana",
    "an apple",
    "a sandwich",
    "an orange",
    "broccoli",
    "a carrot",
    "a hot dog",
    "a pizza",
    "a donut",
    "a cake",
    "a chair",
    "a couch",
    "a potted plant",
    "a bed",
    "a dining table",
    "a toilet",
    "a TV",
    "a laptop",
    "a mouse",
    "a remote control",
    "a keyboard",
    "a cell phone",
    "a microwave",
    "an oven",
    "a toaster",
    "a sink",
    "a refrigerator",
    "a book",
    "a clock",
    "a vase",
    "scissors",
    "a teddy bear",
    "a hair dryer",
    "a toothbrush",
]


def pairs(labels):
    counts = Counter(i for tags in labels for i in tags)
    joint = Counter((i, j) for tags in labels for i in tags for j in tags if i != j)
    for (i, j), n in sorted(joint.items()):
        if i and j and n >= 2 and counts[i] - n >= 3:
            yield i, j


def evaluate(model, processor, index, labels, cases):
    rows = []
    for i, j in cases:
        methods = search(model, processor, index, NAMES[i], NAMES[j])
        for method, ids in methods.items():
            rows.append(
                dict(
                    subject=NAMES[i],
                    excluded=NAMES[j],
                    method=method,
                    **measure(ids, labels, i, j),
                )
            )
    return rows


def summarize(rows):
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [r for r in rows if r["method"] == method]
        print(
            f"{method:18}",
            *[
                f"{k} = {np.mean([r[k] for r in group]):.2%}"
                for k in ("precision", "recall", "violations")
            ],
        )


def main():
    photos, labels, _names = sample()
    model, processor = load_model()
    index = build_index(encode_images(model, processor, photos))
    for path, cases in [
        ("results.csv", [(i, 0) for i in CASES]),
        ("objects.csv", list(pairs(labels))),
    ]:
        print(path, len(cases), "queries", flush=True)
        rows = evaluate(model, processor, index, labels, cases)
        summarize(rows)
        with Path(path).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
