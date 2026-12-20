"""Regenerate paper 4 tables and Figure 1 from released outputs:
results/paper_numbers.json (code/paper_numbers.py), results/phaseC/metrics_calibration.json (code/phase_c.py),
results/phaseG/rag_mcnemar.json (code/phase_g.py). Run from vecdb/paper/."""
import json, math, statistics as st, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "../results/"
N = json.load(open(R + "paper_numbers.json")); C = json.load(open(R + "phaseC/metrics_calibration.json")); G = json.load(open(R + "phaseG/rag_mcnemar.json"))
SETS = ["fiqa", "scifact", "nfcorpus", "trec-covid"]; B = "__bge-base-en-v1.5"
ENG = [("qdrant", "Qdrant"), ("weaviate", "Weaviate"), ("chroma", "Chroma"), ("pgvector", "pgvector"), ("milvus", "Milvus")]
w = lambda f, rows: open(f, "w").write("\n".join(rows) + "\n")
w("recall_rows.tex", [f"{l} & " + " & ".join(f"{N[s]['eng'][e]['recall']:.3f} / {N[s+B]['eng'][e]['recall']:.3f}" for s in SETS) + f" & {N['nq']['eng'][e]['recall']:.3f} \\\\" for e, l in ENG])
w("differs_rows.tex", [f"{l} & " + " & ".join(f"{100*N[s]['eng'][e]['set_differs']:.0f} / {100*N[s+B]['eng'][e]['set_differs']:.0f}" for s in SETS) + f" & {100*N['nq']['eng'][e]['set_differs']:.0f} \\\\" for e, l in ENG])
AS = SETS + [s + B for s in SETS]; rows = []
for e, l in ENG:
    g = lambda k: [C[s]["configs"][f"{e}__dflt-efdef"][k] for s in AS]; rb = [N[s]["eng"][e]["rebuild_set_differs"] for s in AS]
    rows.append(f"{l} & {min(g('robust_0.9')):.2f}--{max(g('robust_0.9')):.2f} & {100*max(g('zero_recall')):.1f} & {min(g('inv_ratio')):.3f} & {100*min(rb):.0f}--{100*max(rb):.0f} & {100*N['nq']['eng'][e]['rebuild_set_differs']:.0f} \\\\")
w("robust_rows.tex", rows)
M = ["qwen25-3b", "qwen25-7b", "llama32-3b", "phi4-mini"]; get = lambda m, run: next((x for x in G if x["model"] == m and x["run"] == run), None)
fmt = lambda p: (r"$<\!10^{-%d}$" % int(-math.log10(p))) if p < 1e-3 else ("%.3f" % p if p < 0.1 else "%.2f" % p)
rows = []
for e, l in ENG:
    for cd, lab in [("dflt-efdef", "default"), ("dflt-ef128", "$ef{=}128$"), ("dflt-ef512", "$ef{=}512$")]:
        xs = [get(m, f"{e}__{cd}") for m in M]
        if not all(xs): rows.append(f"{l} & {lab} & \\multicolumn{{8}}{{c}}{{not run (out of memory at this setting)}} \\\\"); continue
        cells = [f"{100*(x['contains_run']-x['contains_exact']):+.1f} & {fmt(x['contains_p_holm'])}" for x in xs]
        rows.append(f"{l} & {lab} & {100*st.mean(x['context_changed'] for x in xs):.0f} & " + " & ".join(cells) + r" \\")
w("rag_rows.tex", rows)
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e4df", "grid.linewidth": 0.6, "axes.axisbelow": True})
fig, ax = plt.subplots(figsize=(4.4, 2.6))
for (e, l), c, mk in zip([("pgvector", "pgvector"), ("milvus", "Milvus"), ("chroma", "Chroma"), ("weaviate", "Weaviate"), ("qdrant", "Qdrant")], ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"], "osDDv".replace("DD", "^D")):
    xs, ys = [], []
    for i, cd in enumerate(["dflt-efdef", "dflt-ef128", "dflt-ef512"]):
        v = [100 * (x["contains_run"] - x["contains_exact"]) for x in G if x["run"] == f"{e}__{cd}" and x["model"] in M]
        if len(v) == len(M): xs.append(i); ys.append(sum(v) / len(M))
    ax.plot(xs, ys, color=c, marker=mk, lw=2, ms=6, markeredgecolor="white", markeredgewidth=1, label=l)
ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels(["default", "ef = 128", "ef = 512"]); ax.set_xlim(-0.15, 2.15)
ax.set_ylabel("Answer accuracy vs exact search\n(percentage points)"); ax.legend(frameon=False, ncol=5, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.5)
fig.tight_layout(); fig.savefig("figs/answer_gap.pdf"); print("tables and figure regenerated")
