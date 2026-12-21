"""NQ held-out calibration: seeded half of the 3,452 queries picks the smallest swept ef whose mean Recall@10 meets the target; report the other half."""
import json, os, random
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); R = f"{B}/results/nq/"
ex = {str(q): [str(x) for x in v[:10]] for q, v in json.load(open(R + "exact__default__k10.json"))["results"].items()}
qs = sorted(ex); rnd = random.Random(0); rnd.shuffle(qs); cal, test = qs[:len(qs)//2], qs[len(qs)//2:]
out = {}
for e in ["qdrant", "weaviate", "chroma", "pgvector", "milvus"]:
    runs = {}
    for ef in [40, 64, 128, 256, 512]:
        f = f"{R}{e}__dflt-ef{ef}__k10.json"
        if os.path.exists(f):
            j = json.load(open(f)); r = {str(q): [str(x) for x in v[:10]] for q, v in j["results"].items()}
            rec = lambda sub: sum(len(set(r[q]) & set(ex[q])) / 10 for q in sub) / len(sub)
            runs[ef] = {"cal": rec(cal), "test": rec(test), "qps": round(len(qs) / j["search_sec"], 1) if j.get("search_sec") else None}
    o = {"sweep": runs}
    for t in [0.95, 0.98]:
        pick = next((ef for ef in sorted(runs) if runs[ef]["cal"] >= t), None)
        o[f"target_{t}"] = None if pick is None else {"ef": pick, "test_recall": runs[pick]["test"], "qps": runs[pick]["qps"]}
    out[e] = o
json.dump(out, open(R + "../nq_calibration.json", "w"), indent=1)
for e, o in out.items(): print(e, {k: v for k, v in o.items() if k != "sweep"}, {ef: round(v["test"], 3) for ef, v in o["sweep"].items()})
