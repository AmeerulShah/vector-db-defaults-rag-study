"""Client-environment check: build an index once, then query the same index from a macOS client and from an Ubuntu container client;
also recompute exact search on both. Usage: xclient.py build|query|exact <engine|exact> <dataset> <tag>; base dir from $VDB (default ..)."""
import json, os, sys, numpy as np
B = os.environ.get("VDB", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
mode, eng, ds, tag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else ""
D = f"{B}/data/{ds}"; ids = json.load(open(f"{D}/corpus_ids.json")); qids = json.load(open(f"{D}/query_ids.json")); Q = np.load(f"{D}/queries.npy")
out = f"{B}/results/xclient"; os.makedirs(out, exist_ok=True); k = 10
def save(res): json.dump({"engine": eng, "tag": tag, "results": dict(zip(qids, res))}, open(f"{out}/{ds}__{eng}__{tag}.json", "w")); print("saved", eng, tag)
if mode == "build":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from engines import ENGINES
    X = np.asarray(np.load(f"{D}/corpus.npy", mmap_mode="r")); ENGINES[eng]().load(ids, X); print("built", eng)
elif mode == "exact":
    import faiss; X = np.asarray(np.load(f"{D}/corpus.npy", mmap_mode="r")); ix = faiss.IndexFlatIP(X.shape[1]); ix.add(X)
    _, I = ix.search(Q, k); save([[ids[j] for j in row] for row in I])
elif eng == "qdrant":
    from qdrant_client import QdrantClient
    c = QdrantClient(url="http://127.0.0.1:6333", timeout=600, check_compatibility=False)
    save([[ids[p.id] for p in c.query_points("bench", query=q.tolist(), limit=k).points] for q in Q])
elif eng == "pgvector":
    import psycopg; from pgvector.psycopg import register_vector
    conn = psycopg.connect("postgresql://postgres:bench@127.0.0.1:5432/postgres", autocommit=True); register_vector(conn)
    save([[ids[r[0]] for r in conn.execute("SELECT id FROM bench ORDER BY embedding <=> %s LIMIT %s", (q, k)).fetchall()] for q in Q])
