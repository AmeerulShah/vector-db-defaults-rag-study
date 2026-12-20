"""Phase C + G metrics on saved per-query results (no new runs).
Per dataset/engine/config: mean Recall@10 vs exact, Robustness-delta@10 (Wang et al. 2025), zero-recall rate,
1/Ratio@10 (Dimitropoulos & Mamoulis 2026; cosine distance), nDCG@10 vs BEIR qrels, QPS.
Calibration remedy: on a seeded half of the queries pick the smallest ef whose mean recall meets 0.90/0.95/0.98,
then report the other half. Usage: phase_c.py [dataset ...]"""
import json, os, sys, glob, random, math
import numpy as np
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SETS = sys.argv[1:] or ["fiqa", "scifact", "nfcorpus", "trec-covid", "fiqa__bge-base-en-v1.5", "scifact__bge-base-en-v1.5",
                        "nfcorpus__bge-base-en-v1.5", "trec-covid__bge-base-en-v1.5"]
DELTAS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]; TARGETS = [0.90, 0.95, 0.98]; K = 10
def ndcg(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:K]))
    ideal = sorted(rel.values(), reverse=True)[:K]; idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else None
out = {}
for ds in SETS:
    D, R = f"{B}/data/{ds}", f"{B}/results/{ds}"
    X = np.load(f"{D}/corpus.npy", mmap_mode="r"); Q = np.load(f"{D}/queries.npy")
    row = {d: i for i, d in enumerate(json.load(open(f"{D}/corpus_ids.json")))}; qids = json.load(open(f"{D}/query_ids.json"))
    qrow = {q: i for i, q in enumerate(qids)}; qrels = json.load(open(f"{D}/qrels.json"))
    ex = json.load(open(f"{R}/exact__default__k10.json"))["results"]
    ex = {str(q): [str(d) for d in v[:K]] for q, v in ex.items()}
    def sims(q, ids):
        v = np.asarray(X[[row[i] for i in ids if i in row]], dtype=np.float32); qv = Q[qrow[q]]
        s = v @ qv / (np.linalg.norm(v, axis=1) * np.linalg.norm(qv) + 1e-12); return np.sort(s)[::-1]
    exs = {q: sims(q, ex[q]) for q in ex}
    rnd = random.Random(0); qs = sorted(ex); rnd.shuffle(qs); cal, test = set(qs[: len(qs) // 2]), set(qs[len(qs) // 2:])
    res = {}
    for f in sorted(glob.glob(f"{R}/*__k10.json")):
        name = os.path.basename(f)[:-len("__k10.json")]
        if name.startswith("exact__"): continue
        j = json.load(open(f)); rr = {str(q): [str(d) for d in v[:K]] for q, v in j["results"].items()}
        per = {}
        for q in ex:
            got = rr.get(q, []); rec = len(set(got) & set(ex[q])) / K
            s = sims(q, got) if got else np.array([]); e = exs[q]
            ratio = float(np.mean([min(1.0, (1 - e[i]) / max(1e-9, 1 - s[i])) if i < len(s) else 0.0 for i in range(K)]))
            per[q] = (rec, ratio, ndcg(got, qrels[q]) if q in qrels else None)
        def summ(sub):
            r = [per[q][0] for q in sub]; n = [per[q][2] for q in sub if per[q][2] is not None]
            return {"n": len(r), "recall": float(np.mean(r)), "zero_recall": float(np.mean([x == 0 for x in r])),
                    **{f"robust_{d}": float(np.mean([x >= d for x in r])) for d in DELTAS},
                    "inv_ratio": float(np.mean([per[q][1] for q in sub])), "ndcg10": float(np.mean(n)) if n else None}
        m = summ(per); m["qps"] = round(len(qs) / j["search_sec"], 1) if j.get("search_sec") else None
        m["load_sec"] = j.get("load_sec"); m["cal"] = summ(cal); m["test"] = summ(test); m["ef"] = j.get("ef"); res[name] = m
    # calibration: per engine and build (dflt / matched), smallest swept ef meeting the target on the calibration half
    calib = {}
    for name in res:
        eng, tag = name.split("__", 1)
        for build in ("dflt", "matched"):
            if not tag.startswith(build + "-ef") or tag.endswith("efdef"): continue
            calib.setdefault((eng, build), []).append((int(tag.split("-ef")[1]), name))
    cal_out = {}
    for (eng, build), lst in calib.items():
        lst.sort()
        for t in TARGETS:
            pick = next((n for ef, n in lst if res[n]["cal"]["recall"] >= t), None)
            cal_out[f"{eng}__{build}__{t}"] = None if pick is None else {"config": pick, "ef": res[pick]["ef"], "test": res[pick]["test"], "qps": res[pick]["qps"]}
    out[ds] = {"configs": res, "calibration": cal_out}
    print(ds, len(res), "configs", flush=True)
os.makedirs(f"{B}/results/phaseC", exist_ok=True)
json.dump(out, open(f"{B}/results/phaseC/metrics_calibration.json", "w"), indent=1)
# compact table: defaults vs exact
with open(f"{B}/results/phaseC/defaults_summary.csv", "w") as fh:
    fh.write("dataset,engine,recall10,zero_recall,robust_0.9,robust_0.2,inv_ratio10,ndcg10,qps,cal95_ef,cal95_test_recall\n")
    for ds, o in out.items():
        for name, m in o["configs"].items():
            if not name.endswith("__dflt-efdef"): continue
            eng = name.split("__")[0]; c = o["calibration"].get(f"{eng}__dflt__0.95")
            fh.write(f"{ds},{eng},{m['recall']:.4f},{m['zero_recall']:.4f},{m['robust_0.9']:.4f},{m['robust_0.2']:.4f},{m['inv_ratio']:.4f},{m['ndcg10'] or 0:.4f},{m['qps']},{c['ef'] if c else 'NA'},{c['test']['recall'] if c else 'NA'}\n")
print("PHASEC_DONE")
