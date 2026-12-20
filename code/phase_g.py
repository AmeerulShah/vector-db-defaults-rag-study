"""Phase G statistics. (1) RAG answers (NQ): per model x engine x condition vs exact-context answers:
accuracy (containment, EM, F1), flips, exact McNemar on containment and on EM. (2) Retrieval (all sets): paired bootstrap
(20k resamples, seed 0) of mean Recall@10 and nDCG@10 difference vs exact for each engine's default and calibrated (ef128) runs.
Holm across each family of tests. Output: results/phaseG/*.json + rag_table.csv"""
import json, os, glob, math, random
import numpy as np
from math import comb
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); O = f"{B}/results/phaseG"; os.makedirs(O, exist_ok=True)
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)
def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); m = len(ps); run = 0
    for r, i in enumerate(idx): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj
rows = []
for d in sorted(glob.glob(f"{B}/results/nq/answers_*")):
    model = os.path.basename(d)[len("answers_"):]
    ex = json.load(open(f"{d}/exact__default__k10.json"))
    for f in sorted(glob.glob(f"{d}/*__k10.json")):
        name = os.path.basename(f)[:-len("__k10.json")]
        if name.startswith("exact"): continue
        r = json.load(open(f)); qs = [q for q in ex if q in r]
        row = {"model": model, "run": name, "n": len(qs)}
        for m in ("contains", "em"):
            b = sum(ex[q][m] and not r[q][m] for q in qs); c = sum(r[q][m] and not ex[q][m] for q in qs)
            row[f"{m}_exact"] = sum(ex[q][m] for q in qs) / len(qs); row[f"{m}_run"] = sum(r[q][m] for q in qs) / len(qs)
            row[f"{m}_lost"] = b; row[f"{m}_gained"] = c; row[f"{m}_p"] = mcnemar(b, c)
        row["f1_exact"] = sum(ex[q]["f1"] for q in qs) / len(qs); row["f1_run"] = sum(r[q]["f1"] for q in qs) / len(qs)
        row["answer_changed"] = sum(ex[q]["answer"] != r[q]["answer"] for q in qs) / len(qs)
        row["context_changed"] = sum(ex[q]["docs"] != r[q]["docs"] for q in qs) / len(qs)
        rows.append(row)
for m in ("contains", "em"):
    for r, a in zip(rows, holm([r[f"{m}_p"] for r in rows])): r[f"{m}_p_holm"] = a
json.dump(rows, open(f"{O}/rag_mcnemar.json", "w"), indent=1)
with open(f"{O}/rag_table.csv", "w") as fh:
    cols = ["model", "run", "n", "context_changed", "answer_changed", "contains_exact", "contains_run", "contains_lost", "contains_gained", "contains_p_holm", "em_exact", "em_run", "em_p_holm", "f1_exact", "f1_run"]
    fh.write(",".join(cols) + "\n")
    for r in rows: fh.write(",".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
# retrieval bootstrap
M = json.load(open(f"{B}/results/phaseC/metrics_calibration.json"))
print("rag rows", len(rows), flush=True)
boot = []
rng = np.random.default_rng(0)
for ds, o in M.items():
    pass  # per-query vectors are not stored in metrics file; recompute below from raw results
def load(ds, name):
    j = json.load(open(f"{B}/results/{ds}/{name}__k10.json"))["results"]; return {str(q): [str(x) for x in v[:10]] for q, v in j.items()}
def ndcg(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(rel.values(), reverse=True)[:10]; idcg = sum(x / math.log2(i + 2) for i, x in enumerate(ideal)); return dcg / idcg if idcg else None
for ds in M:
    ex = load(ds, "exact__default"); qrels = json.load(open(f"{B}/data/{ds}/qrels.json"))
    for name in M[ds]["configs"]:
        if not (name.endswith("__dflt-efdef") or name.endswith("__dflt-ef128")): continue
        r = load(ds, name); qs = [q for q in ex if q in qrels and q in r]
        drec = [len(set(r[q]) & set(ex[q])) / 10 - 1.0 for q in qs]
        dnd = [ndcg(r[q], qrels[q]) - ndcg(ex[q], qrels[q]) for q in qs]
        def bs(v):
            v = np.asarray(v, dtype=float); n = len(v)
            means = v[rng.integers(0, n, size=(20000, n))].mean(axis=1)
            p = 2 * min((means >= 0).mean(), (means <= 0).mean())
            return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(min(1.0, p))
        mu, lo, hi, p = bs(dnd)
        boot.append({"dataset": ds, "run": name, "n": len(qs), "recall_drop": sum(drec) / len(drec), "ndcg_diff": mu, "ci_lo": lo, "ci_hi": hi, "p": p})
    print(ds, flush=True)
for r, a in zip(boot, holm([b["p"] for b in boot])): r["p_holm"] = a
json.dump(boot, open(f"{O}/ndcg_bootstrap.json", "w"), indent=1)
print("PHASEG_DONE", len(boot))
