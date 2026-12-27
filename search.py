"""Text-to-image search. Labels are only used for evaluation."""

import hashlib
import io
import os
import re
import zipfile
from pathlib import Path

import faiss
import numpy as np
import requests
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL = os.getenv("CLIP_PATH", "openai/clip-vit-base-patch32")
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
DIGEST = "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e"


def sample():
    path = Path("coco128.zip")
    if path.exists():
        data = path.read_bytes()
    else:
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected COCO128 archive. Verify the download.")
    if not path.exists():
        path.write_bytes(data)
    photos, labels, names = [], [], []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".jpg") or "/images/" not in name:
                continue
            photos.append(Image.open(io.BytesIO(archive.read(name))).convert("RGB"))
            names.append(Path(name).name)
            label = name.replace("/images/", "/labels/")[:-4] + ".txt"
            labels.append(
                {
                    int(row.split()[0])
                    for row in (
                        archive.read(label).splitlines()
                        if label in archive.namelist()
                        else []
                    )
                    if row.strip()
                }
            )
    assert len(photos) == 128
    return photos, labels, names


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CLIPModel.from_pretrained(MODEL).eval().to(
        device
    ), CLIPProcessor.from_pretrained(MODEL, use_fast=False)


def unit(features):
    return torch.nn.functional.normalize(features, dim=-1).float().cpu().numpy()


@torch.inference_mode()
def encode_images(model, processor, photos):
    chunks = []
    for i in range(0, len(photos), 8):
        batch = processor(images=photos[i : i + 8], return_tensors="pt").to(
            model.device
        )
        chunks.append(unit(model.get_image_features(**batch)))
    return np.vstack(chunks)


@torch.inference_mode()
def encode_text(model, processor, phrases):
    batch = processor(
        text=["a photo of " + p for p in phrases],
        padding=True,
        truncation=True,
        max_length=77,
        return_tensors="pt",
    ).to(model.device)
    return unit(model.get_text_features(**batch))


def build_index(vectors):
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype="float32"))
    return index


def rank(index, vectors, weight=0.5, k=5):
    # Dot products with normalized CLIP vectors give cosine similarities.
    pos, neg, full, together = vectors
    queries = np.stack(
        [pos, full, pos - weight * neg, pos + weight * (pos - together)]
    ).astype("float32")
    _, ids = index.search(queries, min(k, index.ntotal))
    return dict(
        zip(["Include only", "Full sentence", "Exclusion score", "Paired prompts"], ids)
    )


def search(model, processor, index, include, exclude="", weight=0.5, k=5):
    include, exclude = include.strip(), exclude.strip()
    if not include:
        raise ValueError("Enter a subject.")
    if not exclude:
        q = encode_text(model, processor, [include])
        return {"Include only": index.search(q, min(k, index.ntotal))[1][0]}
    phrases = [
        include,
        exclude,
        include + " without " + exclude,
        include + " with " + exclude,
    ]
    return rank(index, encode_text(model, processor, phrases), weight, k)


CASES = {
    2: "a car",
    3: "a motorcycle",
    4: "an airplane",
    7: "a truck",
    15: "a cat",
    16: "a dog",
    41: "a cup",
    60: "a dining table",
}


def parse_query(text):
    """Accept a subject, optionally followed by one exclusion clause."""
    parts = re.split(
        r"\b(?:without|excluding)\b", " ".join(text.split()), flags=re.IGNORECASE
    )
    if len(parts) > 2 or any(not part.strip() for part in parts):
        raise ValueError(
            "Try a subject alone or one exclusion, like 'a dog without people'."
        )
    subject = parts[0].strip()
    excluded = parts[1].strip() if len(parts) == 2 else ""
    if subject.casefold() == excluded.casefold():
        raise ValueError("Choose a different subject and exclusion.")
    return subject, excluded


def measure(ids, labels, subject, excluded):
    relevant = {
        i for i, tags in enumerate(labels) if subject in tags and excluded not in tags
    }
    if not relevant or not len(ids):
        raise ValueError("Evaluation requires relevant images and retrieved images.")
    hits = len(relevant.intersection(ids))
    violations = sum(excluded in labels[i] for i in ids)
    return {
        "recall": hits / len(relevant),
        "precision": hits / len(ids),
        "violations": violations / len(ids),
        "ids": " ".join(map(str, ids)),
    }
