"""Attach gold short answers to BEIR NQ test queries by matching question text to google-research-datasets/nq_open (validation).
Writes ../data/nq/answers.json {query_id: [answers]} and prints coverage."""
import json, os, re
from datasets import load_dataset
D = os.path.join(os.path.dirname(__file__), "..", "data", "nq")
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
qa = {norm(r["question"]): r["answer"] for r in load_dataset("google-research-datasets/nq_open", split="validation")}
qids = json.load(open(f"{D}/query_ids.json")); qtext = {str(q["_id"]): q["text"] for q in load_dataset("BeIR/nq", "queries", split="queries")}
ans = {q: qa[norm(qtext[q])] for q in qids if norm(qtext[q]) in qa}
json.dump(ans, open(f"{D}/answers.json", "w")); print("matched", len(ans), "of", len(qids))
