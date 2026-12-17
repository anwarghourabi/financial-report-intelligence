import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from langchain_qdrant import RetrievalMode

from config import EVAL_PATH
from retrieval import search, get_vector_store

K_VALUES = [1, 3, 5, 10]
K_MAX = max(K_VALUES)

questions = pd.read_json(EVAL_PATH / "financebench_subset.jsonl", lines=True)
qrels = json.load(open(EVAL_PATH / "qrels.json"))
questions = questions[questions["financebench_id"].map(lambda i: len(qrels.get(i, [])) > 0)]
print(f"{len(questions)} questions with qrels")


def precision(k, rels, ret):
    return sum(1 for d in ret[:k] if d in rels) / k


def recall(k, rels, ret):
    return sum(1 for d in ret[:k] if d in rels) / len(rels)


def hit(k, rels, ret):
    return 1.0 if any(d in rels for d in ret[:k]) else 0.0


def reciprocal_rank(rels, ret):
    for rank, d in enumerate(ret, start=1):
        if d in rels:
            return 1 / rank
    return 0.0


results = list()
for mode in [RetrievalMode.DENSE, RetrievalMode.SPARSE, RetrievalMode.HYBRID]:
    store = get_vector_store(mode)
    for use_reranker in [False, True]:
        scores = {f"{m}@{k}": [] for m in ["P", "R", "Hit"] for k in K_VALUES}
        scores["MRR"] = []
        for _, q in questions.iterrows():
            rels = set(qrels[q["financebench_id"]])
            docs = search(q["question"], doc_name=q["doc_name"], k=K_MAX,
                          use_reranker=use_reranker, store=store)
            ret = [str(d.metadata["_id"]) for d in docs]  # Qdrant point id of each chunk
            for k in K_VALUES:
                scores[f"P@{k}"].append(precision(k, rels, ret))
                scores[f"R@{k}"].append(recall(k, rels, ret))
                scores[f"Hit@{k}"].append(hit(k, rels, ret))
            scores["MRR"].append(reciprocal_rank(rels, ret))
        row = {"mode": mode.value, "reranker": use_reranker}
        row.update({name: round(sum(v) / len(v), 3) for name, v in scores.items()})
        results.append(row)
        print(row)

df = pd.DataFrame(results)
print("\n", df.to_string(index=False))
df.to_csv(EVAL_PATH / "retrieval_results.csv", index=False)