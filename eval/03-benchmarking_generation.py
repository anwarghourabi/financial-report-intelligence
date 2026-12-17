import os
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from config import EVAL_PATH, FINANCEBENCH_PATH, LLM_MODEL
from rag import answer_question
from retrieval import format_docs_with_citations
from agent import ask

load_dotenv()

N_QUESTIONS = 10  # put 10 for a first test, then 82
SLEEP = 2  # seconds between questions (Groq free tier rate limits)

# 1. Questions + year of each report
questions = pd.read_json(EVAL_PATH / "financebench_subset.jsonl",
                         lines=True).head(N_QUESTIONS)
docs_info = pd.read_json(FINANCEBENCH_PATH / "data/financebench_document_information.jsonl",
                         lines=True)
year_of = dict(zip(docs_info["doc_name"], docs_info["doc_period"]))

# 2. LLM judge
judge_llm = ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"), model_name=LLM_MODEL,
                     temperature=0)


class Judgement(BaseModel):
    correct: bool = Field(description="True if the answer is equivalent to the reference answer (same figures, rounding allowed)")
    faithful: bool = Field(description="True if every claim of the answer is supported by the context")
    explanation: str = Field(description="One short sentence")


judge_prompt = ChatPromptTemplate.from_template(
    '''
You are evaluating a financial question answering system.

Question : {question}
Reference answer : {reference}
System answer : {answer}
Context retrieved by the system :
{context}

1. correct : is the system answer equivalent to the reference answer ?
   Same figures (rounding and units like "$1.5 billion" vs "$1,500 million" are OK).
   If the reference is a figure and the system says "I don't know", it is NOT correct.
2. faithful : is every claim of the system answer supported by the context ?
   If the context is "not available", answer faithful = true.
'''
)

judge_chain = (
    judge_prompt | judge_llm.with_structured_output(Judgement, method="json_schema")
).with_retry(stop_after_attempt=3)


def judge(question, reference, answer, context="not available"):
    return judge_chain.invoke({
        "question": question, "reference": reference, "answer": answer, "context": context,
    })


# 3. Run both systems on every question
rows = list()
for i, q in enumerate(questions.itertuples(), start=1):
    print(f"[{i}/{len(questions)}] {q.financebench_id}")
    year = int(year_of.get(q.doc_name, 0)) or None

    # 3.1 Simple RAG (company + year given)
    try:
        rag_result, rag_docs = answer_question(q.question, company=q.company, year=year)
        rag_answer = rag_result.answer
        rag_cited = len(rag_result.sources) > 0
        rag_judge = judge(q.question, q.answer, rag_answer,
                          format_docs_with_citations(rag_docs))
    except Exception as e:
        rag_answer, rag_cited, rag_judge = f"ERROR {e}", False, None

    # 3.2 Agent (raw question, new conversation for each question)
    try:
        agent_answer, tool_calls = ask(q.question, thread_id=f"eval_{q.financebench_id}")
        agent_cited = "p." in agent_answer
        agent_judge = judge(q.question, q.answer, agent_answer)
    except Exception as e:
        agent_answer, tool_calls, agent_cited, agent_judge = f"ERROR {e}", [], False, None

    rows.append({
        "id": q.financebench_id,
        "question": q.question,
        "reference": q.answer,
        "rag_answer": rag_answer,
        "rag_correct": rag_judge.correct if rag_judge else False,
        "rag_faithful": rag_judge.faithful if rag_judge else False,
        "rag_cited": rag_cited,
        "agent_answer": agent_answer,
        "agent_tools": ", ".join(c["name"] for c in tool_calls),
        "agent_correct": agent_judge.correct if agent_judge else False,
        "agent_cited": agent_cited,
    })
    time.sleep(SLEEP)

# 4. Save details + summary
df = pd.DataFrame(rows)
df.to_csv(EVAL_PATH / "generation_details.csv", index=False)

summary = pd.DataFrame([
    {"system": "RAG (company + year given)",
     "accuracy": df["rag_correct"].mean(), "faithfulness": df["rag_faithful"].mean(),
     "citation_rate": df["rag_cited"].mean()},
    {"system": "Agent (raw question)",
     "accuracy": df["agent_correct"].mean(), "faithfulness": None,
     "citation_rate": df["agent_cited"].mean()},
]).round(3)
print("\n", summary.to_string(index=False))
summary.to_csv(EVAL_PATH / "generation_results.csv", index=False)