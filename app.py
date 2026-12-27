"""Streamlit interface for Frame Finder."""

import csv
import io
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from search import build_index, encode_images, load_model, parse_query, sample, search

st.set_page_config(page_title="Frame Finder", page_icon="🔎", layout="wide")


@st.cache_resource
def encoder():
    return load_model()


@st.cache_resource
def demo():
    photos, _, names = sample()
    return photos, names, build_index(encode_images(*encoder(), photos))


def uploaded_gallery(files):
    if len(files) > 100:
        st.error("Choose at most 100 photos.")
        st.stop()
    key = [(f.file_id, f.name) for f in files]
    if st.session_state.get("key") != key:
        photos, names = [], []
        for f in files:
            try:
                with Image.open(io.BytesIO(f.getvalue())) as im:
                    if im.width * im.height > 25_000_000:
                        raise ValueError
                    im.thumbnail((1024, 1024))
                    photos.append(ImageOps.exif_transpose(im).convert("RGB"))
                    names.append(f.name)
            except (OSError, ValueError, Image.DecompressionBombError):
                st.warning(
                    "Skipped an unreadable image or one larger than 25 megapixels."
                )
        if not photos:
            st.stop()
        st.session_state.collection = (
            photos,
            names,
            build_index(encode_images(*encoder(), photos)),
        )
        st.session_state.key = key
    return st.session_state.collection


def show_results(title, ids):
    st.subheader(title)
    for col, i in zip(st.columns(len(ids)), ids):
        with col:
            st.image(
                ImageOps.pad(photos[i], (480, 360), color="#eceff1"), width="stretch"
            )
            st.caption(f"{int(i)} · {names[i]}")


st.caption("FRAME FINDER   /   CLIP + FAISS")
st.title("Search by what’s in the photo and what’s missing")
st.sidebar.header("Collection")
uploads = st.sidebar.file_uploader(
    "Add up to 100 photos or use COCO128",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)
weight = st.sidebar.slider("Exclusion weight", 0.0, 1.0, 0.5, 0.05)
st.sidebar.caption(
    "Higher weights can also remove useful matches. Zero restores the subject-only ranking."
)
compare = st.sidebar.checkbox("Show all four rankings")
with st.form("query"):
    query = st.text_input(
        "Search",
        "a dog without people",
        max_chars=180,
        help="Try a car excluding a truck, or a simple subject like a cat.",
    )
    st.form_submit_button("Search photos", type="primary")
try:
    topic, avoid = parse_query(query)
except ValueError as error:
    st.warning(str(error))
    st.stop()

try:
    with st.spinner(
        "Preparing the gallery. The first run downloads CLIP and sample photos."
    ):
        if uploads:
            photos, names, index = uploaded_gallery(uploads)
        else:
            st.session_state.pop("collection", None)
            st.session_state.pop("key", None)
            photos, names, index = demo()
    rankings = search(*encoder(), index, topic, avoid, weight)
except (OSError, ValueError, RuntimeError) as error:
    st.error(
        f"Could not prepare the search. Check the model and gallery downloads. {error}"
    )
    st.stop()

st.caption(
    f"{len(photos)} {'photo' if len(photos) == 1 else 'photos'}  ·  {'Uploaded collection' if uploads else 'COCO128'}"
    "  ·  Ranked by similarity. Exclusions can still appear."
)
if avoid:
    show_results("Paired prompts", rankings["Paired prompts"])
    show_results("Standard CLIP · full sentence", rankings["Full sentence"])
    if compare:
        show_results("Subject alone", rankings["Include only"])
        show_results("Direct subtraction", rankings["Exclusion score"])
else:
    show_results("Subject alone", rankings["Include only"])

with st.expander("How does the comparison work?"):
    st.write(
        "Standard CLIP embeds the whole sentence. Direct subtraction penalizes similarity to "
        "the excluded object. Paired prompts move away from the subject pictured with that object."
    )
    st.caption(
        "Saved experiment · 121 queries on 5,000 COCO val2017 images. These numbers do not score your uploads."
    )
    folder = Path(__file__).parent / "validation"
    with (folder / "summary.csv").open() as f:
        data = list(csv.DictReader(f))
    nearest = min(
        {float(r["weight"]) for r in data if r["weight"]},
        key=lambda x: (abs(x - weight), x),
    )
    st.write(
        f"Nearest tested weight **{nearest:g}**  ·  Active search weight **{weight:g}**"
    )
    table = []
    for r in data:
        if r["weight"] and float(r["weight"]) != nearest:
            continue
        table.append(
            {
                "Method": {
                    "Exclusion score": "Direct subtraction",
                    "Include only": "Subject alone",
                }.get(r["method"], r["method"]),
                "Precision@5": f"{float(r['precision']):.2%}",
                "Recall@5": f"{float(r['recall']):.2%}",
                "Violation rate@5": f"{float(r['violations']):.2%}",
            }
        )
    st.table(table)
    st.image((folder / "weights.svg").read_text(encoding="utf-8"), width="stretch")
