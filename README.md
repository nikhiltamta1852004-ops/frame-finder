# Frame Finder · Negation-aware multimodal image retrieval

Search a photo collection for **a dog without a frisbee**. When pretrained CLIP received that whole sentence, three of the top five photos had a frisbee label and only one matched the request. Separating the subject and the exclusion returned three matches and zero frisbee labels with both adjusted rankings.

[Run locally](#run-locally) · [Search code](search.py) · [Benchmark](benchmark.py) · [Per-query results](objects.csv)

## Which ranking works best?

On 121 object-exclusion queries, **direct subtraction** found the most correct images. **Paired prompts** returned the fewest images containing the unwanted object. Moving from direct subtraction to paired prompts prevented 10 violations but lost 24 correct matches.

![Breakdown of 605 result slots per method into matches, unrelated images and violations](comparison.svg)

| Ranking | Precision@5 ↑ | Recall@5 ↑ | Violation rate@5 ↓ |
|---|---:|---:|---:|
| Full sentence (standard CLIP) | 19.67% | 22.19% | 28.26% |
| Subject only | 22.31% | 25.23% | 12.73% |
| Direct subtraction | **24.46%** | **27.72%** | 8.10% |
| Paired prompts | 20.50% | 23.18% | **6.45%** |

The gallery contains 128 COCO images. For every ordered pair of distinct non-person categories, the benchmark requires at least three images with the subject alone relative to the exclusion and two containing both objects. This produces 28 distinct subjects and 40 distinct exclusions. Labels select the queries and score results. They never enter the search index.

## Run locally

On Windows, install Python 3.12, download and extract the repository, then double-click **run.bat**. It creates a virtual environment, installs CPU dependencies and starts Streamlit on localhost. Alternatively, run these commands from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

On macOS or Linux, use Python 3.12 and run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

The first search downloads [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) (~605 MB) and the [COCO128 sample](https://docs.ultralytics.com/datasets/detect/coco128/) (~7 MB). The app caches the model and sample index in memory. Set CLIP_PATH to a local Hugging Face model directory to reuse an existing download.

1. Search for `a dog without a frisbee` and enable **Show all four rankings**.
2. Set the exclusion weight to zero. Both adjusted rankings return to the subject-only order.
3. Try `a car excluding a truck` or simply `a cat`. The parser supports one exclusion clause and standardizes “excluding” to “without”.
4. Upload up to 100 JPG or PNG files to replace the sample gallery. Uploaded images are indexed in the current session. Clear the uploads to restore COCO128.

## How it works

[PyTorch](https://pytorch.org/) runs the pretrained CLIP encoders without fine-tuning. Image and text vectors are normalized to unit length in a shared 512-dimensional space. Each text prompt starts with “a photo of”. [FAISS](https://github.com/facebookresearch/faiss) IndexFlatIP performs exact inner product search over the image vectors. Search costs O(Nd) for N images of dimension d.

Let **P** encode the subject, **E** the excluded object, and **T** the subject *with* the unwanted object. The default weight **w** is 0.5.

| Method | Query vector |
|---|---|
| Full sentence | Embedding of “a dog without a frisbee” |
| Subject only | P |
| Direct subtraction (Exclusion score in CSV) | P − wE |
| Paired prompts | P + w(P − T) |

The paired method uses the difference between “a dog” and “a dog with a frisbee” to estimate what to suppress. Adjusted scores combine cosine similarities. They cannot certify that an object is absent.

## Reproduce the results

In the activated environment, run the commands below. The benchmark overwrites both CSVs. The chart reads objects.csv. The tests verify all saved scores against the gallery annotations when coco128.zip is present.

```bash
python benchmark.py
python chart.py
python -m unittest -v
```

Each CSV row stores the top five zero-based IDs in alphabetically sorted image order. The app displays these IDs beside the filenames. A hit requires the subject label and no excluded label. Precision divides hits by five, recall divides hits by the number of relevant photos, and violation rate counts photos with the excluded label divided by five. Scores are averaged equally across queries.

### Original pilot · excluding people

[Eight queries](results.csv) use a car, motorcycle, airplane, truck, cat, dog, cup and dining table. Each excludes people.

| Method | Precision@5 | Recall@5 | Violation rate@5 |
|---|---:|---:|---:|
| Full sentence | 47.50% | 56.71% | 30.00% |
| Subject only | 47.50% | 55.67% | 25.00% |
| Direct subtraction | 42.50% | 50.98% | 25.00% |
| Paired prompts | 47.50% | 54.96% | 15.00% |

Paired prompts were developed after seeing the first three pilot results. Both experiments reuse the same small gallery, many queries overlap, and missing annotations count as absence. For the airplane query, a photo of a toilet enters the paired top five. The next validation step would use a separate collection with independently labelled queries.

Independent, AI-assisted project inspired by [IIT Delhi’s project list, #13](https://col7364iitd.github.io/projects/). Tested on Python 3.12, PyTorch 2.8 CPU, Transformers 4.52.4 and FAISS CPU 1.16.1. The model and gallery are downloaded from their providers.
