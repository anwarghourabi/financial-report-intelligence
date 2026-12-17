import json
import os
import random
import sys
import time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
import pandas as pd
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from config import QDRANT_URL, COLLECTION_NAME, EVAL_PATH, PDF_PATH
load_dotenv()
random.seed(42)
TEST_RATIO = 0.3        # 30 % of the questions are kept for the test
N_SYNTHETIC = 300       # number of synthetic questions to generate
SLEEP = 2               # seconds between LLM calls (Groq rate limits)
client = QdrantClient(url=QDRANT_URL)
def get_chunks(doc_name):
    """All the chunks of one document : list of dicts (id, page, text, metadata)."""
    flt = Filter(must=[FieldCondition(key="metadata.doc_name", 
match=MatchValue(value=doc_name))])
    chunks, offset = list(), None
    while True:
        points, offset = client.scroll(COLLECTION_NAME, scroll_filter=flt, limit=256,
                                       offset=offset, with_payload=True)
        for p in points:
            chunks.append({
                "id": str(p.id),
                "page": p.payload["metadata"]["page"],
                "text": p.payload["page_content"],
                "metadata": p.payload["metadata"],
            })
        if offset is None:
            return chunks
# 1. Train / test split of the FinanceBench questions (saved, so every script uses the same)
questions = pd.read_json(EVAL_PATH / "financebench_subset.jsonl", lines=True)
qrels = json.load(open(EVAL_PATH / "qrels.json"))
ids = [i for i in questions["financebench_id"] if qrels.get(i)]
random.shuffle(ids)
n_test = int(len(ids) * TEST_RATIO)
split = {"test": sorted(ids[:n_test]), "train": sorted(ids[n_test:])}
json.dump(split, open(EVAL_PATH / "split.json", "w"), indent=2)
print(f"Train : {len(split['train'])} questions, test : {len(split['test'])} questions")
# pages used by the test questions : forbidden for training
test_pages = set()
for _, q in questions[questions["financebench_id"].isin(split["test"])].iterrows():
    for ev in q["evidence"]:
        test_pages.add((ev["doc_name"], ev["evidence_page_num"]))
# 2. Real pairs : train questions + their relevant chunks (from qrels)
pairs = list()
train_questions = questions[questions["financebench_id"].isin(split["train"])]
for _, q in train_questions.iterrows():
    points = client.retrieve(COLLECTION_NAME, ids=qrels[q["financebench_id"]], 
with_payload=True)
    for p in points:
        pairs.append({"question": q["question"], "passage": p.payload["page_content"],
                      "source": "financebench"})
print(f"{len(pairs)} real pairs")
# 3. Synthetic pairs : the LLM writes a question for random passages
llm = ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"), model_name="openai/gpt-oss-20b", 
temperature=0.7)
gen_prompt = ChatPromptTemplate.from_template(
    '''
    You are creating a dataset of financial questions.
    Here is a passage from the {doc_type} {year} report of {company}.
    Write ONE specific question that a financial analyst could ask and that this passage 
answers
    (a figure, a change, a reason, a risk...). Mention the company and the fiscal year.
    Return only the question, nothing else.
    Passage :
    {passage}
    '''
)
gen_chain = (gen_prompt | llm | StrOutputParser()).with_retry(stop_after_attempt=3)
def is_good_passage(chunk):
    """Long enough, with figures, and not a test evidence page."""
    text = chunk["text"]
    n_digits = sum(c.isdigit() for c in text)
    key = (chunk["metadata"]["doc_name"], chunk["page"])
    return len(text) > 400 and n_digits > 20 and key not in test_pages
doc_names = [f.stem for f in PDF_PATH.glob("*.pdf")]
chunks_cache = dict()
n_generated = 0
while n_generated < N_SYNTHETIC:
    doc_name = random.choice(doc_names)
    if doc_name not in chunks_cache:
chunks_cache[doc_name] = [c for c in get_chunks(doc_name) if is_good_passage(c)]
if not chunks_cache[doc_name]:
continue
chunk = random.choice(chunks_cache[doc_name])
m = chunk["metadata"]
try:
question = gen_chain.invoke({
"doc_type": str(m["doc_type"]).upper(), "year": m["year"],
"company": m["company"], "passage": chunk["text"],
}).strip().strip('"')
except Exception as e:
print("Error :", e)
time.sleep(10)
continue
if len(question) > 15:
pairs.append({"question": question, "passage": chunk["text"], "source": "synthetic"})
n_generated += 1
print(f"[{n_generated}/{N_SYNTHETIC}] {question}")
time.sleep(SLEEP)
# 4. Save
with open(EVAL_PATH / "train_pairs.jsonl", "w", encoding="utf-8") as f:
for p in pairs:
f.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"Saved {len(pairs)} training pairs in eval/train_pairs.jsonl")