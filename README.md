# Frame Finder · Negation-aware multimodal image retrieval

Search for **a frisbee without a dog**. Standard CLIP returned five photos of dogs with frisbees. Subtracting a weighted embedding of “a dog” returned five frisbee photos without a dog label.

[Run locally](#run-locally) · [Visual walkthrough](walkthrough.ipynb) · [Search code](search.py) · [Validation scores](validation/summary.csv) · [Top-five IDs](validation/rankings.csv)

## Results on 5,000 images

The experiment reuses the 121 object-exclusion queries from the small COCO128 pilot on a separate gallery of **5,000 COCO val2017 photos**. Each method returns five photos per query, giving 605 result slots. At the original weight of 0.5, direct subtraction produced **115 more matches** and **203 fewer violations** than the full sentence.

| Ranking | Precision@5 ↑ | Recall@5 ↑ | Violation rate@5 ↓ |
|---|---:|---:|---:|
| Full sentence (standard CLIP) | 33.88% | 1.09% | 40.33% |
| Subject only | 47.60% | 1.47% | 11.57% |
| Direct subtraction | **52.89%** | **1.65%** | **6.78%** |
| Paired prompts | 46.61% | 1.50% | 7.44% |

A **match** has the requested label and lacks the excluded label. A **violation** has the excluded label, even if the subject is missing. Unrelated photos count toward neither. Precision divides matches by five. Recall divides them by the number of valid photos in the gallery. For example, returning five matches out of 66 relevant frisbee photos gives 100% precision but only 7.58% recall. The table averages each metric over queries.

### What happens when the penalty increases?

![Three plots of precision, recall and violation rate versus exclusion weight](validation/weights.svg)

Across the five tested weights, direct subtraction reached its highest Precision@5 at **0.75 (55.87%)**. Increasing the weight to 1.0 lowered the violation rate from 4.79% to 4.46%, but precision fell to 53.88%. These are exploratory comparisons on the same validation set. The app keeps its original default of 0.5. At zero, both adjusted methods reproduce the subject-only ranking.

### Two searches worth inspecting

| Query at weight 0.5 | Full sentence | Direct subtraction |
|---|---|---|
| A frisbee without a dog | 0 matches, 5 violations | 5 matches, 0 violations |
| A knife without a fork | 2 matches, 1 violation | 0 matches, 0 violations |

In the knife example, the adjusted ranking put scissors first. Eliminating forks also pushed valid knife photos out of the top five. The two examples were selected after evaluation to illustrate this difference.

Open the [notebook](walkthrough.ipynb) for the saved comparison. Run section 3 to display all 40 result slots across the two queries and four methods locally, with annotation labels and COCO IDs. The repository stores rankings and retrieves the photographs from the dataset when needed.

### Reproduce the experiment

After [setting up Python](#run-locally), run these commands from the repository root in the activated environment.

```bash
python -m pip install jupyterlab
python -m jupyter lab walkthrough.ipynb
```

For a fresh evaluation, run the following commands separately. Encoding 5,000 images on a CPU can take several minutes. The scripts replace the saved validation tables and plot.

```bash
python validate.py
python plot_validation.py
python -m unittest -v
```

[validate.py](validate.py) downloads and checks the SHA-256 digest of the [LibreYOLO COCO val2017 archive](https://huggingface.co/datasets/LibreYOLO/coco-val2017) (~812 MB). All 5,000 images are indexed, including 48 without annotation files. Missing annotations count as absent, so an unlabelled object can go undetected. The validation CSV uses official image IDs. The pilot CSVs use zero-based positions. The gallery changed while the queries stayed fixed, so these results measure performance on new images for the same queries. No fine-tuning was performed.

## Original COCO128 pilot

On the 121 pilot queries, **direct subtraction** found the most correct images. **Paired prompts** returned the fewest images containing the unwanted object. Moving from direct subtraction to paired prompts prevented 10 violations but lost 24 correct matches.

![Breakdown of 605 result slots per method into matches, unrelated images and violations](comparison.svg)

| Ranking | Precision@5 ↑ | Recall@5 ↑ | Violation rate@5 ↓ |
|---|---:|---:|---:|
| Full sentence (standard CLIP) | 19.67% | 22.19% | 28.26% |
| Subject only | 22.31% | 25.23% | 12.73% |
| Direct subtraction | **24.46%** | **27.72%** | 8.10% |
| Paired prompts | 20.50% | 23.18% | **6.45%** |

The pilot gallery contains 128 COCO images. For every ordered pair of distinct non-person categories, the benchmark requires at least three images with the subject alone relative to the exclusion and two containing both objects. This produces 28 distinct subjects and 40 distinct exclusions. Labels select the queries and score results. They never enter the search index.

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

The app uses the small sample gallery by default. Expand **How does the comparison work?** to compare the nearest tested weight on the saved 5,000-image experiment. The first search downloads [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) (~605 MB) and the [COCO128 sample](https://docs.ultralytics.com/datasets/detect/coco128/) (~7 MB). The app caches the model and sample index in memory. Set CLIP_PATH to a local Hugging Face model directory to reuse an existing download.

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

Paired prompts were developed after seeing the first three pilot results. Both pilot experiments reuse the same small gallery, many queries overlap, and missing annotations count as absence. For the airplane query, a photo of a toilet enters the paired top five. An independent set of human-written queries would test more varied language.

Independent, AI-assisted project inspired by [IIT Delhi’s project list, #13](https://col7364iitd.github.io/projects/). Tested on Python 3.12, PyTorch 2.8 CPU, Transformers 4.52.4 and FAISS CPU 1.16.1. The model and gallery are downloaded from their providers.
