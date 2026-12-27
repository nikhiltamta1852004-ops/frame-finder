"""Run the frozen COCO128 object queries on COCO val2017."""

import csv
import hashlib
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from benchmark import NAMES
from search import build_index, encode_images, encode_text, load_model, measure, rank

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "val.zip"
OUT = ROOT / "validation"
URL = "https://huggingface.co/datasets/LibreYOLO/coco-val2017/resolve/main/coco-val2017.zip"
DIGEST = "cec509d5cb4279286fff3ea61083ca8539ca0d0d52b05ffb7b9d549b9181a102"
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = ("precision", "recall", "violations")


def archive():
    DATA.parent.mkdir(exist_ok=True)
    path = DATA if DATA.exists() else DATA.with_suffix(".part")
    if path != DATA:
        with (
            requests.get(URL, stream=True, timeout=120) as response,
            path.open("wb") as f,
        ):
            response.raise_for_status()
            for block in response.iter_content(1024 * 1024):
                f.write(block)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError(f"Unexpected validation archive. Check {path}.")
    if path != DATA:
        path.replace(DATA)
    return zipfile.ZipFile(DATA)


def gallery(z):
    files = set(z.namelist())
    photos = sorted(p for p in files if "/images/val2017/" in p and p.endswith(".jpg"))
    labels = []
    for name in photos:
        key = name.replace("/images/", "/labels/")[:-4] + ".txt"
        lines = z.read(key).splitlines() if key in files else []
        labels.append({int(row.split()[0]) for row in lines if row.strip()})
    if len(photos) != 5000 or sum(map(bool, labels)) != 4952:
        raise ValueError("Unexpected COCO validation split")
    return photos, labels


def image(z, name):
    with Image.open(io.BytesIO(z.read(name))) as im:
        return im.convert("RGB")


def cases():
    with (ROOT / "objects.csv").open() as f:
        return list(
            dict.fromkeys((r["subject"], r["excluded"]) for r in csv.DictReader(f))
        )


def prompts(model, processor, queries):
    phrases = [(s, e, f"{s} without {e}", f"{s} with {e}") for s, e in queries]
    unique = list(dict.fromkeys(p for group in phrases for p in group))
    vectors = np.vstack(
        [
            encode_text(model, processor, unique[i : i + 16])
            for i in range(0, len(unique), 16)
        ]
    )
    lookup = dict(zip(unique, vectors))
    return [np.stack([lookup[p] for p in group]) for group in phrases]


def sweep(index, text, queries, labels, ids):
    for (s, e), vectors in zip(queries, text, strict=True):
        i, j = NAMES.index(s), NAMES.index(e)
        relevant = sum(i in tags and j not in tags for tags in labels)
        for w in WEIGHTS:
            for method, top in rank(index, vectors, w).items():
                baseline = method in ("Include only", "Full sentence")
                if baseline and w:
                    continue
                m = measure(top, labels, i, j)
                yield {
                    "subject": s,
                    "excluded": e,
                    "method": method,
                    "weight": "" if baseline else w,
                    "relevant": relevant,
                    "hits": round(m["precision"] * 5),
                    "violations": round(m["violations"] * 5),
                    "image_ids": " ".join(ids[t] for t in top),
                }


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        n = int(row["hits"])
        groups[row["method"], row["weight"]].append(
            (n / 5, n / int(row["relevant"]), int(row["violations"]) / 5)
        )
    for (method, weight), group in groups.items():
        yield dict(
            method=method,
            weight=weight,
            queries=len(group),
            **dict(zip(METRICS, np.mean(group, axis=0).round(8))),
        )


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(vectors, text, queries, labels, ids):
    if len(ids) != len(set(ids)) or len(ids) != len(vectors) or len(labels) != len(ids):
        raise ValueError(
            "Each image requires a unique ID, an embedding and a label set."
        )
    rows = list(sweep(build_index(vectors), text, queries, labels, ids))
    write("rankings.csv", rows)
    write("summary.csv", list(summary(rows)))
    print((OUT / "summary.csv").read_text())


def main():
    model, processor = load_model()
    queries = cases()
    with archive() as z:
        files, labels = gallery(z)
        chunks = []
        for i in range(0, len(files), 32):
            batch = [image(z, name) for name in files[i : i + 32]]
            chunks.append(encode_images(model, processor, batch))
            if i % 320 == 0:
                print(f"Encoded {i + len(batch)} / {len(files)}", flush=True)
    evaluate(
        np.vstack(chunks),
        prompts(model, processor, queries),
        queries,
        labels,
        [Path(p).stem for p in files],
    )


if __name__ == "__main__":
    main()
