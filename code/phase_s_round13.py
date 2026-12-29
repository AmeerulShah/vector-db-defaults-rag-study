"""Further checks (2026-12-28), from stored results. -> results/phaseS/round13.json
A thinning (see phase_s_round12.py) also for blind spots; B recurrence against questions of the same difficulty (matched on the similarity of the tenth closest passage); C errors of the predictors with one product left out, also for the similarity ratio; D the repairs on both builds with the NQ questions; E Weaviate with effort 203."""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; pc=lambda v:100*float(np.mean(v)); out={}; rng=np.random.default_rng(13); f=300000/2681468
lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)])
X=np.load(f"{T}/exact_bge-small.npz"); JM=np.load(f"{T}/exact_marco.npz")["marco_I"][:,:10]; Jn=X["nq_I"][:,:10]; tn=np.load(f"{T}/top3000all_bge-small_nq.npy",mmap_mode="r"); tm=np.load(f"{T}/top3000all_marco_marco.npy",mmap_mode="r"); A={}
for nm,I,TOP in [(f"nq {t}",np.load(f"{V}/bge-small__pgvector__{t}.npz")["nq_D_I"],tn) for t in ("v1","v5","v6")]+[(f"marco {t}",np.load(f"{V}/marco__pgvector__{t}.npz")["marco_D_I"],tm) for t in ("v1","v5")]:
    b=[]
    for i in range(len(I)): p={int(x):r for r,x in enumerate(TOP[i])}; b.append(min((p.get(int(x),3000) for x in I[i] if x>=0),default=3000))
    b=np.array(b); w=rng.binomial(b[:,None].repeat(2000,1),f); A[nm]={"blind %":pc(b>=1),"blind after thinning %":100*float((w>=1).mean()),"complete after thinning %":100*float((w>=10).mean()),"complete misses: quartiles of the rank of the best returned passage":[float(v) for v in np.percentile(b[b>=10]+1,[25,50,75])]}
out["A thinning"]=A; print(json.dumps(A,indent=1))
P=np.load(f"{S}/per_query.npz"); ei=np.load(f"{S}/exact_top200.npz"); s10=ei["sim"][:,9]; ex=ei["idx"][:,:10]; BD=("dflt","dfltrep1","dfltrep2"); M={}
for e in E:
    L=[lost(P[f"idx__{e}__{b}-efdef"],ex) for b in BD]; r=[]; m=[]; o=np.argsort(s10,kind="stable"); rank=np.empty(len(o),int); rank[o]=np.arange(len(o))
    for i in range(3):
        for j in range(3):
            if i==j: continue
            bl=np.where(L[i])[0]; ok=np.where(~L[i][o])[0]; r.append(L[j][bl].mean())
            v=[]
            for q in bl: k=np.searchsorted(ok,rank[q]); c=ok[max(0,k-5):k+5]; v.append(L[j][o[c]].mean())      # ten questions that did not fail in build i, nearest in the similarity of the tenth closest passage
            m.append(np.mean(v))
    M[e]={"recur %":pc(r),"questions of the same difficulty %":pc(m),"any question %":pc([x.mean() for x in L])}
out["B matched"]=M; print(json.dumps(M,indent=1))
ms=json.load(open(f"{S}/measures.json")); y=np.array([c[1] for c in ms["configurations"]]); fam=np.array([c[0].split()[0] for c in ms["configurations"]]); nw=~np.isin(fam,["white-box","cluster"]); C={}
r12=json.load(open(f"{S}/round12b.json"))["nq"]; 
def errs(x):
    fit=lambda x,y:float((x*y).sum()/(x*x).sum()); e_=np.zeros(len(y))
    for g in sorted(set(fam)): t=fam==g; e_[t]=y[t]-fit(x[~t],y[~t])*x[t]
    w=y[nw]-fit(x[nw],y[nw])*x[nw]; a=y-fit(x,y)*x; return {"all":round(float(np.sqrt((a**2).mean())),3),"product left out":round(float(np.sqrt((e_**2).mean())),3),"products only":round(float(np.sqrt((w**2).mean())),3)}
for k in ("1 - average recall (ten)","1 - recall of the first five","recall below 0.2 (at most one of ten returned)","returned at most 3 of ten","closest lost"): C[k]=errs(np.array(ms["measures"][k]["values"]))
if "values" in r12.get("1 - similarity ratio @5",{}): C["1 - similarity ratio @5"]=errs(np.array(r12["1 - similarity ratio @5"]["values"]))
out["C left out"]=C; print(json.dumps(C,indent=1)); print("cases per point",ms["by number lost"])
eq=json.load(open(f"{S}/equalcheck.json"))["Weaviate, effort 203"]; out["E weaviate 203"]=eq; print(json.dumps(eq)[:1500]); json.dump(out,open(f"{S}/round13.json","w"),indent=1); print("ROUND13_DONE")
