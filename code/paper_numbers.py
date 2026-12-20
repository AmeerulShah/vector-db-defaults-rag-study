"""Compact numbers for the paper 4 write-up (no new runs): per dataset x engine at defaults and matched builds."""
import json, os, itertools, glob
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SETS = ["fiqa", "scifact", "nfcorpus", "trec-covid", "fiqa__bge-base-en-v1.5", "scifact__bge-base-en-v1.5", "nfcorpus__bge-base-en-v1.5", "trec-covid__bge-base-en-v1.5", "nq"]
ENG = ["qdrant", "weaviate", "chroma", "pgvector", "milvus"]
def load(ds, name):
    f = f"{B}/results/{ds}/{name}__k10.json"
    if not os.path.exists(f): return None
    j = json.load(open(f)); return {str(q): [str(x) for x in v[:10]] for q, v in j["results"].items()}, j.get("load_sec"), j.get("search_sec")
out = {}
for ds in SETS:
    ex, _, _ = load(ds, "exact__default"); qs = list(ex); o = {"n_queries": len(qs), "eng": {}}
    dflt = {}; mat = {}
    for e in ENG:
        d = load(ds, f"{e}__dflt-efdef"); m = load(ds, f"{e}__matched-ef128")
        r = {}
        if d:
            res, ls, ss = d; dflt[e] = res
            r["recall"] = sum(len(set(res[q]) & set(ex[q])) / 10 for q in qs) / len(qs)
            r["set_differs"] = sum(set(res[q]) != set(ex[q]) for q in qs) / len(qs)
            r["load_sec"] = ls; r["qps"] = round(len(qs) / ss, 1) if ss else None
        if m: mat[e] = m[0]; r["matched128_recall"] = sum(len(set(m[0][q]) & set(ex[q])) / 10 for q in qs) / len(qs)
        reps = [x for x in [load(ds, f"{e}__rep{i}") or load(ds, f"{e}__dfltrep{i}-efdef") for i in (1, 2, 3)] if x]
        if d and len(reps) < 3: reps = [d] + reps
        reps = [x[0] for x in reps][:3]
        if len(reps) >= 2:
            pr = list(itertools.combinations(reps, 2)); r["rebuild_set_differs"] = sum(sum(set(a[q]) != set(b[q]) for q in qs) / len(qs) for a, b in pr) / len(pr); r["n_builds"] = len(reps)
        o["eng"][e] = r
    def cross(D):
        pr = list(itertools.combinations(D, 2))
        return [sum(set(D[a][q]) != set(D[b][q]) for q in qs) / len(qs) for a, b in pr] if pr else []
    cd, cm = cross(dflt), cross(mat)
    o["cross_default_min_max"] = [min(cd), max(cd)] if cd else None; o["cross_matched_min_max"] = [min(cm), max(cm)] if cm else None
    out[ds] = o; print(ds, flush=True)
json.dump(out, open(f"{B}/results/paper_numbers.json", "w"), indent=1); print("NUMBERS_DONE")
