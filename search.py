"""Text-to-image search. Labels are only used for evaluation."""
import io, zipfile, hashlib, os
from pathlib import Path
import requests, faiss, numpy as np, torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

MODEL = os.getenv('CLIP_PATH', 'openai/clip-vit-base-patch32')
URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip'
DIGEST = '61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e'

def sample():
    path = Path('coco128.zip')
    if path.exists():
        data = path.read_bytes()
    else:
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError('Unexpected COCO128 archive. Verify the download.')
    if not path.exists():
        path.write_bytes(data)
    photos, labels, names = [], [], []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith('.jpg') or '/images/' not in name:
                continue
            photos.append(Image.open(io.BytesIO(archive.read(name))).convert('RGB'))
            names.append(Path(name).name)
            label = name.replace('/images/', '/labels/')[:-4]+'.txt'
            labels.append({int(row.split()[0]) for row in (archive.read(label).splitlines() if label in archive.namelist() else []) if row.strip()})
    assert len(photos) == 128
    return photos, labels, names

def load_model():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return CLIPModel.from_pretrained(MODEL).eval().to(device), CLIPProcessor.from_pretrained(MODEL, use_fast=False)

def unit(features):
    return torch.nn.functional.normalize(features, dim=-1).float().cpu().numpy()

@torch.inference_mode()
def encode_images(model, processor, photos):
    chunks = []
    for i in range(0, len(photos), 8):
        batch = processor(images=photos[i:i+8], return_tensors='pt').to(model.device)
        chunks.append(unit(model.get_image_features(**batch)))
    return np.vstack(chunks)

@torch.inference_mode()
def encode_text(model, processor, phrases):
    batch = processor(text=['a photo of '+p for p in phrases], padding=True,
                      truncation=True, max_length=77, return_tensors='pt').to(model.device)
    return unit(model.get_text_features(**batch))

def build_index(vectors):
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype='float32'))
    return index

def rank(index, vectors, weight=0.5, k=5):
    # Dot products with normalized CLIP vectors give cosine similarities.
    pos, neg, full, together = vectors
    queries = np.stack([pos, full, pos - weight*neg, pos + weight*(pos - together)]).astype('float32')
    _, ids = index.search(queries, min(k, index.ntotal))
    return dict(zip(['Include only','Full sentence','Exclusion score','Paired prompts'], ids))

def search(model, processor, index, include, exclude='', weight=0.5, k=5):
    include, exclude = include.strip(), exclude.strip()
    if not include:
        raise ValueError('Enter a subject.')
    if not exclude:
        q = encode_text(model, processor, [include])
        return {'Include only': index.search(q, min(k,index.ntotal))[1][0]}
    phrases = [include, exclude, include+' without '+exclude, include+' with '+exclude]
    return rank(index, encode_text(model,processor,phrases),weight,k)

CASES = {2:'a car', 3:'a motorcycle', 4:'an airplane', 7:'a truck',
         15:'a cat', 16:'a dog', 41:'a cup', 60:'a dining table'}

def evaluate(model, processor, index, labels, weight=0.5, k=5):
    rows = []
    for cls, subject in CASES.items():
        relevant = {i for i,s in enumerate(labels) if cls in s and 0 not in s}
        assert relevant and any(cls in s and 0 in s for s in labels)
        for method, ids in search(model,processor,index,subject,'people',weight,k).items():
            hits = len(set(ids) & relevant)
            rows.append(dict(subject=subject, method=method,
                             recall=hits/len(relevant), precision=hits/len(ids),
                             violations=sum(0 in labels[i] for i in ids)/len(ids),
                             ids=' '.join(map(str,ids))))
    return rows

def report(rows):
    for method in dict.fromkeys(row['method'] for row in rows):
        group = [r for r in rows if r['method']==method]
        print(f'{method:18}', *[f'{key} = {np.mean([r[key] for r in group]):.1%}' for key in ('recall','precision','violations')])
