"""Pilot: retrieve top-k for every query from each engine at defaults; save per-query id lists. Usage: run_pilot.py <dataset> <engine,...> [k] [tag]"""
import json, os, sys, time
import numpy as np
from engines import ENGINES
ds, names = sys.argv[1], sys.argv[2].split(","); k = int(sys.argv[3]) if len(sys.argv) > 3 else 10; tag = sys.argv[4] if len(sys.argv) > 4 else "default"
D = os.path.join(os.path.dirname(__file__), "..", "data", ds); R = os.path.join(os.path.dirname(__file__), "..", "results", ds); os.makedirs(R, exist_ok=True)
X, Q = np.load(f"{D}/corpus.npy"), np.load(f"{D}/queries.npy"); ids = json.load(open(f"{D}/corpus_ids.json")); qids = json.load(open(f"{D}/query_ids.json"))
for n in names:
    e = ENGINES[n](); t0 = time.time(); e.load(ids, X); t1 = time.time(); res = e.search(Q, k); t2 = time.time()
    json.dump({"engine": n, "tag": tag, "k": k, "load_sec": round(t1 - t0, 1), "search_sec": round(t2 - t1, 1), "results": dict(zip(qids, res))},
              open(f"{R}/{n}__{tag}__k{k}.json", "w"))
    print(f"{n}: load {t1 - t0:.0f}s search {t2 - t1:.1f}s", flush=True)
