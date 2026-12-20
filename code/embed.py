"""Embed a BEIR dataset once (corpus + test queries) and cache float32 vectors, so every engine gets identical inputs.
Usage: embed.py <beir_name> [model]  ->  ../data/<name>/{corpus_ids.json, corpus.npy, query_ids.json, queries.npy, qrels.json, meta.json}"""
import json, os, sys, hashlib, time
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
name = sys.argv[1]; model_id = sys.argv[2] if len(sys.argv) > 2 else "BAAI/bge-small-en-v1.5"
tag = name if model_id == "BAAI/bge-small-en-v1.5" else name + "__" + model_id.split("/")[-1]   # second embedding model gets its own folder
out = os.path.join(os.path.dirname(__file__), "..", "data", tag); os.makedirs(out, exist_ok=True)
corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus"); queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
qrels = load_dataset(f"BeIR/{name}-qrels", split="test")
rel = {}
for r in qrels:
    if r["score"] > 0: rel.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
qs = [q for q in queries if str(q["_id"]) in rel]
m = SentenceTransformer(model_id, device="mps"); t = time.time()
docs = [(d["title"] + "\n" + d["text"]).strip() for d in corpus]
C = np.lib.format.open_memmap(f"{out}/corpus.npy", mode="w+", dtype=np.float32, shape=(len(docs), m.get_sentence_embedding_dimension()))
for s in range(0, len(docs), 50000):     # chunked so multi-million corpora fit in memory and progress is visible
    C[s:s + 50000] = m.encode(docs[s:s + 50000], batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    print("embedded", min(s + 50000, len(docs)), "of", len(docs), round(time.time() - t), "s", flush=True)
C.flush()
Q = m.encode(["Represent this sentence for searching relevant passages: " + q["text"] for q in qs], batch_size=128, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
np.save(f"{out}/queries.npy", Q)
json.dump([str(d["_id"]) for d in corpus], open(f"{out}/corpus_ids.json", "w")); json.dump([str(q["_id"]) for q in qs], open(f"{out}/query_ids.json", "w"))
json.dump(rel, open(f"{out}/qrels.json", "w"))
json.dump({"dataset": name, "model": model_id, "n_docs": len(docs), "n_queries": len(qs), "dim": int(C.shape[1]), "embed_sec": round(time.time() - t, 1),
           "corpus_sha256": hashlib.sha256(C.tobytes()).hexdigest(), "queries_sha256": hashlib.sha256(Q.tobytes()).hexdigest()}, open(f"{out}/meta.json", "w"), indent=1)
print("EMBED_DONE", C.shape, Q.shape)
