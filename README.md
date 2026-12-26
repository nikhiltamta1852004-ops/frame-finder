# Frame Finder
Search a photo collection using a subject and an optional exclusion. This independent, AI-assisted prototype takes its research question from [IIT Delhi’s image retrieval project list, project 13](https://col7364iitd.github.io/projects/). It covers a small pilot, with no course affiliation, training or publication claim.

## Run

On Windows with Python 3.12, open PowerShell in the extracted folder and run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The first run needs internet for dependencies, model weights (~605 MB) and sample photos (~7 MB). The local app processes photos in Python. Use the sidebar to select up to 100 JPG or PNG files. Type “a dog” in Find and “people” in Exclude. The app accepts two fields and does not parse arbitrary logical expressions. Clear Exclude to run ordinary search. Try zero weight to check that the adjusted lists reproduce the subject-only order.

Run these commands in the same folder for tests and the benchmark. The benchmark replaces results.csv. IDs are zero-based positions in the alphabetically sorted gallery.
```powershell
.\.venv\Scripts\python.exe test_search.py
.\.venv\Scripts\python.exe benchmark.py
```

## Pilot
Eight subjects from COCO128 have examples both with and without a person label. We exclude people in each search. Each method returns five images per query. A hit requires the subject label and no person label. Labels are used only for evaluation. Scores are averages across queries. Missing labels count as absent, so inspect the images too.

|Method|Precision@5|Recall@5|Person label in top 5|
|---|---:|---:|---:|
|Subject alone|47.5%|55.7%|25%|
|Full sentence|47.5%|56.7%|30%|
|Subtract excluded concept|42.5%|51.0%|25%|
|Paired prompts|47.5%|55.0%|15%|

The paired method was added after seeing the first three results. This is an exploratory comparison on the same small collection. It needs independent validation on new subjects and exclusions. The dataset and weights are downloaded from their respective providers and remain subject to their terms.

## Method and limitations
1. **What does CLIP do?** A pretrained image encoder and text encoder produce 512-dimensional vectors in a shared space. We normalize them to length one. Higher dot products imply stronger matches.
2. **What did you change?** Let P represent “a dog”, E represent “people” and T represent “a dog with people”. The direct penalty searches with P − 0.5 E. The paired method uses P + 0.5(P − T). This pushes away from what changed when we added people to the description. This is a heuristic, not a detector.
3. **Why FAISS?** IndexFlatIP computes exact inner products. Each query costs O(Nd) for N images and d dimensions. We encode the images once. NumPy would also work at this scale. No approximate-search speedup was measured.
4. **What improved?** Against the full sentence, paired prompts gave six fewer person-labelled slots out of 40 and the same 19 correct hits. Mean recall fell 1.7 percentage points. Some irrelevant images replaced violations. In the airplane example the fifth paired result shows a toilet. In the cup query hits fell from two to one.
5. **What would you do next?** Evaluate on held-out NegBench queries with multiple exclusion types, report uncertainty, and try reranking only candidates above a subject-relevance threshold.

## Sources
- [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [COCO128 via Ultralytics](https://docs.ultralytics.com/datasets/detect/coco128/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [NegBench](https://negbench.github.io/) for further evaluation

Test environment: Python 3.12, PyTorch 2.6 CPU, Transformers 4.52.4, FAISS CPU 1.16.1. Results can vary with library and model versions.
