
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

TEST_RATIO = 0.3
N_SYNTHETIC = 300
SLEEP = 2

output_path = EVAL_PATH / "train_pairs.jsonl"

# Connect to Qdrant
client = QdrantClient(url=QDRANT_URL)


def get_chunks(doc_name):
    """Retrieve all chunks of one document from Qdrant."""

    flt = Filter(
        must=[
            FieldCondition(
                key="metadata.doc_name",
                match=MatchValue(value=doc_name)
            )
        ]
    )

    chunks = []
    offset = None

    while True:
        points, offset = client.scroll(
            COLLECTION_NAME,
            scroll_filter=flt,
            limit=256,
            offset=offset,
            with_payload=True
        )

        for p in points:
            chunks.append({
                "id": str(p.id),
                "page": p.payload["metadata"]["page"],
                "text": p.payload["page_content"],
                "metadata": p.payload["metadata"],
            })

        if offset is None:
            return chunks


# 1. Train / test split

questions = pd.read_json(
    EVAL_PATH / "financebench_subset.jsonl",
    lines=True
)

with open(EVAL_PATH / "qrels.json", "r", encoding="utf-8") as f:
    qrels = json.load(f)

ids = [
    i for i in questions["financebench_id"]
    if qrels.get(i)
]

random.shuffle(ids)

n_test = int(len(ids) * TEST_RATIO)

split = {
    "test": sorted(ids[:n_test]),
    "train": sorted(ids[n_test:])
}

with open(EVAL_PATH / "split.json", "w", encoding="utf-8") as f:
    json.dump(split, f, indent=2)

print(
    f"Train : {len(split['train'])} questions, "
    f"test : {len(split['test'])} questions"
)


# 2. Pages forbidden for training

test_pages = set()

for _, q in questions[
    questions["financebench_id"].isin(split["test"])
].iterrows():

    for ev in q["evidence"]:
        test_pages.add((
            ev["doc_name"],
            ev["evidence_page_num"]
        ))


# 3. Load existing pairs or create real pairs

pairs = []

if output_path.exists():

    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))

    print(f"Reprise : {len(pairs)} paires déjà sauvegardées.")

else:

    train_questions = questions[
        questions["financebench_id"].isin(split["train"])
    ]

    for _, q in train_questions.iterrows():

        points = client.retrieve(
            COLLECTION_NAME,
            ids=qrels[q["financebench_id"]],
            with_payload=True
        )

        for p in points:
            pairs.append({
                "question": q["question"],
                "passage": p.payload["page_content"],
                "source": "financebench"
            })

    # Save real pairs immediately
    with open(output_path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"{len(pairs)} paires réelles sauvegardées.")


# 4. Prepare synthetic generation

n_generated = sum(
    1 for p in pairs if p.get("source") == "synthetic"
)

print(f"Questions synthétiques déjà générées : {n_generated}/{N_SYNTHETIC}")

if n_generated < N_SYNTHETIC:

    doc_names = [f.stem for f in PDF_PATH.glob("*.pdf")]

    if not doc_names:
        raise ValueError(f"No PDF documents found in {PDF_PATH}")

    eligible_chunks = []

    for doc_name in doc_names:

        chunks = get_chunks(doc_name)

        for chunk in chunks:

            text = chunk["text"]

            n_digits = sum(c.isdigit() for c in text)

            key = (
                chunk["metadata"]["doc_name"],
                chunk["page"]
            )

            if len(text) > 400 and n_digits > 20 and key not in test_pages:
                eligible_chunks.append(chunk)

    if not eligible_chunks:
        raise ValueError("Aucun passage eligible pour la génération.")

    print(f"{len(eligible_chunks)} passages disponibles.")

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY absent du fichier .env")

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="openai/gpt-oss-20b",
        temperature=0.7
    )

    gen_prompt = ChatPromptTemplate.from_template(
        """
        You are creating a dataset of financial questions.

        Here is a passage from the {doc_type} {year} report of {company}.

        Write ONE specific question that a financial analyst could ask
        and that this passage answers (a figure, a change, a reason, a risk...).

        Mention the company and the fiscal year.

        Return only the question, nothing else.

        Passage:
        {passage}
        """
    )

    # No automatic retry: stop cleanly if Groq returns 429
    gen_chain = gen_prompt | llm | StrOutputParser()

    consecutive_errors = 0

    while n_generated < N_SYNTHETIC:

        chunk = random.choice(eligible_chunks)
        m = chunk["metadata"]

        try:

            question = gen_chain.invoke({
                "doc_type": str(m["doc_type"]).upper(),
                "year": m["year"],
                "company": m["company"],
                "passage": chunk["text"],
            }).strip().strip('"')

        except Exception as e:

            error = str(e)

            print("Erreur :", error)

            if "429" in error or "rate_limit" in error.lower():
                print("Limite Groq atteinte. Arrêt de la génération.")
                break

            consecutive_errors += 1

            if consecutive_errors >= 5:
                print("Trop d'erreurs consécutives. Arrêt.")
                break

            time.sleep(10)
            continue

        consecutive_errors = 0

        if len(question) > 15:

            new_pair = {
                "question": question,
                "passage": chunk["text"],
                "source": "synthetic"
            }

            pairs.append(new_pair)

            # Save each generated question immediately
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(new_pair, ensure_ascii=False) + "\n")

            n_generated += 1

            print(f"[{n_generated}/{N_SYNTHETIC}] {question}")

        time.sleep(SLEEP)


# 5. Final status

print("\n========== RESULTAT ==========")
print(f"Total pairs : {len(pairs)}")
print(f"Real pairs : {sum(1 for p in pairs if p.get('source') == 'financebench')}")
print(f"Synthetic pairs : {n_generated}")
print(f"Fichier : {output_path}")
print("Sauvegarde effectuée.")
