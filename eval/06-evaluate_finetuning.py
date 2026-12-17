import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer

from config import QDRANT_URL, COLLECTION_NAME, DENSE_MODEL, EVAL_PATH, ROOT_PATH

MODELS = {
    "base (all-MiniLM-L6-v2)": DENSE_MODEL,
    "fine-tuned": str(ROOT_PATH / "models" / "minilm-financebench"),
}
K_VALUES = [1, 3, 5, 10]

client = QdrantClient(url=QDRANT_URL)


def get_chunks(doc_name):
    """ids and texts of all the chunks of one document."""
    flt = Filter(must=[FieldCondition(key="metadata.doc_name",
                                      match=MatchValue(value=doc_name))])
    ids, texts, offset = list(), list(), None
    while True:
        points, offset = client.scroll(COLLECTION_NAME, scroll_filter=flt, limit=256,
                                       offset=offset, with_payload=True)
        for p in points:
            ids.append(str(p.id))
            texts.append(p.payload["page_content"])
        if offset is None:
            return ids, texts


# 1. Test questions only
questions = pd.read_json(EVAL_PATH / "financebench_subset.jsonl", lines=True)
qrels = json.load(open(EVAL_PATH / "qrels.json"))
split = json.load(open(EVAL_PATH / "split.json"))
test = questions[questions["financebench_id"].isin(split["test"])]
print(f"{len(test)} test questions")

chunks = {doc: get_chunks(doc) for doc in test["doc_name"].unique()}

# 2. Evaluate each model
results = list()
for name, path in MODELS.items():
    print("Evaluating", name)
    model = SentenceTransformer(path)
    doc_embeddings = {
        doc: model.encode(texts, batch_size=64, normalize_embeddings=True,
                          show_progress_bar=True)
        for doc, (ids, texts) in chunks.items()
    }
    scores = {f"{m}@{k}": [] for m in ["Hit", "R"] for k in K_VALUES}
    scores["MRR"] = []
    for _, q in test.iterrows():
        ids, _ = chunks[q["doc_name"]]
        q_emb = model.encode(q["question"], normalize_embeddings=True)
        similarities = doc_embeddings[q["doc_name"]] @ q_emb  # cosine similarity
        ranked = [ids[i] for i in np.argsort(-similarities)]
        rels = set(qrels[q["financebench_id"]])
        for k in K_VALUES:
            found = sum(1 for d in ranked[:k] if d in rels)
            scores[f"Hit@{k}"].append(1.0 if found else 0.0)
            scores[f"R@{k}"].append(found / len(rels))
        first = next((r for r, d in enumerate(ranked, start=1) if d in rels), None)
        scores["MRR"].append(1 / first if first else 0.0)
    row = {"model": name}
    row.update({m: round(float(np.mean(v)), 3) for m, v in scores.items()})
    results.append(row)

df = pd.DataFrame(results)
print("\n", df.to_string(index=False))
df.to_csv(EVAL_PATH / "finetuning_results.csv", index=False)