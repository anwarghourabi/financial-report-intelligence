import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from config import QDRANT_URL, COLLECTION_NAME, EVAL_PATH

N = 5  # a chunk is relevant if it shares at least N consecutive words with the evidence


def words(text):
    return re.sub(r"\s+", " ", text).strip().split(" ")


def ngrams(text):
    w = words(text)
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def is_relevant(evidence_text, chunk_text):
    return len(ngrams(evidence_text) & ngrams(chunk_text)) > 0


client = QdrantClient(url=QDRANT_URL)
questions = pd.read_json(EVAL_PATH / "financebench_subset.jsonl", lines=True)

qrels = {}
no_match = list()

for _, q in questions.iterrows():
    relevant_ids = set()
    for evidence in q["evidence"]:  # a question can have several evidence pages
        flt = Filter(must=[
            FieldCondition(key="metadata.doc_name",
                           match=MatchValue(value=evidence["doc_name"])),
            FieldCondition(key="metadata.page",
                           match=MatchValue(value=evidence["evidence_page_num"])),
        ])
        chunks, _ = client.scroll(COLLECTION_NAME, scroll_filter=flt, limit=100,
                                  with_payload=True)
        for c in chunks:
            if is_relevant(evidence["evidence_text"], c.payload["page_content"]):
                relevant_ids.add(str(c.id))
    qrels[q["financebench_id"]] = sorted(relevant_ids)
    if not relevant_ids:
        no_match.append(q["financebench_id"])

json.dump(qrels, open(EVAL_PATH / "qrels.json", "w"), indent=2)
print(f"Saved qrels for {len(qrels)} questions. No relevant chunk found for {len(no_match)} questions.")