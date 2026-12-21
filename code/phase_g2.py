"""Phase G2 (2026-12-21): re-test paper 4's nDCG@10 differences vs exact search with the tests Urbano, Lima & Hanjalic
(SIGIR 2019) recommend: paired two-tailed t-test (primary) and sign-flip permutation test (100,000 permutations, check),
95% t confidence intervals, Holm across the same family as phase G. Same runs, queries and nDCG definition as phase_g.py.
Compares significance verdicts with the earlier paired bootstrap. Output: results/phaseG/ndcg_ttest_perm.json"""
import json, os, math
import numpy as np
from scipy import stats
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); O = f"{B}/results/phaseG"
M = json.load(open(f"{B}/results/phaseC/metrics_calibration.json"))
old = {(r["dataset"], r["run"]): r for r in json.load(open(f"{O}/ndcg_bootstrap.json"))}
def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); m = len(ps); run = 0
    for r, i in enumerate(idx): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj
def load(ds, name):
    j = json.load(open(f"{B}/results/{ds}/{name}__k10.json"))["results"]; return {str(q): [str(x) for x in v[:10]] for q, v in j.items()}
def ndcg(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(rel.values(), reverse=True)[:10]; idcg = sum(x / math.log2(i + 2) for i, x in enumerate(ideal)); return dcg / idcg if idcg else None
rng = np.random.default_rng(20261221); P = 100000; out = []
for ds in M:
    ex = load(ds, "exact__default"); qrels = json.load(open(f"{B}/data/{ds}/qrels.json"))
    for name in M[ds]["configs"]:
        if not (name.endswith("__dflt-efdef") or name.endswith("__dflt-ef128")): continue
        r = load(ds, name); qs = [q for q in ex if q in qrels and q in r]
        d = np.array([ndcg(r[q], qrels[q]) - ndcg(ex[q], qrels[q]) for q in qs], float); n = len(d)
        mu = float(d.mean()); se = d.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
        if se == 0: pt, lo, hi, pp = 1.0, mu, mu, 1.0
        else:
            pt = float(stats.ttest_1samp(d, 0).pvalue); tc = stats.t.ppf(0.975, n - 1); lo, hi = mu - tc * se, mu + tc * se
            cnt = 0
            for s in range(0, P, 5000):
                S = rng.integers(0, 2, size=(min(5000, P - s), n)).astype(np.float64) * 2 - 1
                cnt += int((np.abs(S @ d / n) >= abs(mu) - 1e-12).sum())
            pp = (cnt + 1) / (P + 1)
        o = old.get((ds, name), {})
        out.append(dict(dataset=ds, run=name, n=n, ndcg_diff=mu, ci_lo=float(lo), ci_hi=float(hi), p_t=pt, p_perm=float(pp),
                        boot_ci_lo=o.get("ci_lo"), boot_ci_hi=o.get("ci_hi"), boot_p_holm=o.get("p_holm")))
    print(ds, flush=True)
for k in ("p_t", "p_perm"):
    for r, a in zip(out, holm([r[k] for r in out])): r[k + "_holm"] = a
for r in out:
    r["sig_t"] = r["p_t_holm"] < 0.05; r["sig_perm"] = r["p_perm_holm"] < 0.05
    r["sig_boot"] = None if r["boot_p_holm"] is None else r["boot_p_holm"] < 0.05
    r["verdict_changed"] = r["sig_boot"] is not None and r["sig_boot"] != r["sig_t"]
json.dump(out, open(f"{O}/ndcg_ttest_perm.json", "w"), indent=1)
ch = [r for r in out if r["verdict_changed"]]; dis = [r for r in out if r["sig_t"] != r["sig_perm"]]
print("PHASEG2_DONE tests", len(out), "verdicts changed vs bootstrap", len(ch), "t vs perm disagree", len(dis))
for r in ch + dis: print(r["dataset"], r["run"], round(r["ndcg_diff"], 4), "t", round(r["p_t_holm"], 4), "perm", round(r["p_perm_holm"], 4), "boot", r["boot_p_holm"])
