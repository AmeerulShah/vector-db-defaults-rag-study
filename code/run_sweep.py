"""Load each engine once (default or matched build params), then search at several ef values. Saves <engine>__<tag>-ef<ef|def>__k<k>.json.
Usage: run_sweep.py <dataset> <engine,...> <tag> <build: default|m,efc> <efs: def,16,32,...> [k]"""
import json, os, sys, time
import numpy as np
from engines import ENGINES
ds, names, tag, b, efs = sys.argv[1], sys.argv[2].split(","), sys.argv[3], sys.argv[4], sys.argv[5].split(","); k = int(sys.argv[6]) if len(sys.argv) > 6 else 10
build = None if b == "default" else {"m": int(b.split(",")[0]), "efc": int(b.split(",")[1])}
D = os.path.join(os.path.dirname(__file__), "..", "data", ds); R = os.path.join(os.path.dirname(__file__), "..", "results", ds); os.makedirs(R, exist_ok=True)
X, Q = np.load(f"{D}/corpus.npy", mmap_mode="r"), np.load(f"{D}/queries.npy"); ids = json.load(open(f"{D}/corpus_ids.json")); qids = json.load(open(f"{D}/query_ids.json"))
X = np.asarray(X)
for n in names:
    e = ENGINES[n](); t0 = time.time(); e.load(ids, X, build=build); t1 = time.time()
    info = getattr(e, "index_info", None)
    for ef in efs:
        efv = None if ef == "def" else int(ef); t2 = time.time(); res = e.search(Q, k, ef=efv); t3 = time.time()
        json.dump({"engine": n, "tag": f"{tag}-ef{ef}", "build": build, "ef": efv, "k": k, "load_sec": round(t1 - t0, 1), "search_sec": round(t3 - t2, 2),
                   "index_info": info, "results": dict(zip(qids, res))}, open(f"{R}/{n}__{tag}-ef{ef}__k{k}.json", "w"), default=str)
        print(f"{n} {tag} ef={ef}: load {t1 - t0:.0f}s search {t3 - t2:.1f}s", flush=True)
