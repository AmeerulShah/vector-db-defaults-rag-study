"""Further checks (2026-12-28), all from stored results. -> results/phaseS/round12.json
A growth: how many complete misses would remain in a sample of 300,000 passages if every failed search of the full collection stopped at an equally similar passage (passages thinned at random)?
B the guard with its threshold set on the questions that the collection can answer, compared with the uniform effort of the same cost on these questions
C the guard with other shares of repeated searches (cost from the measured rates), next to the uniform effort
D the similarity ratio of Dimitropoulos and Mamoulis as a predictor of the answer loss, on the configurations of phase_s_measures.py and measures2.py"""
import json, os, sys
from math import comb
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; out={}; one=lambda s:np.array(s[:,0] if s.ndim==2 else s); pc=lambda v:100*float(np.mean(v))
lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)]); hits=lambda I,J:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,J)])
def mcn(b,c): m=b+c; return 1.0 if m==0 else min(1.0,2*sum(comb(m,i) for i in range(min(b,c)+1))/2**m)
def bz(z,q): return next(k for k in ("nq_D_I",))
# ---- A
N=2681468; f=300000/N; rng=np.random.default_rng(12); A={}
def thin(I,TOP,J):
    pos=[{int(p):r for r,p in enumerate(row)} for row in TOP]; best=np.array([min((pos[i].get(int(x),3000) for x in I[i] if x>=0),default=3000) for i in range(len(I))]); h=hits(I,J); w=rng.binomial(best[:,None].repeat(2000,1),f)      # better passages that survive the thinning (rank r has r better ones)
    return {"complete misses, full %":pc(h==0),"after thinning %":100*float((w>=10).mean()),"median rank of the best passage in complete misses":float(np.median(best[h==0]+1)),"share of complete misses with best rank above 90 %":pc(best[h==0]>90)}
J=np.load(f"{T}/exact_bge-small.npz"); JM=np.load(f"{T}/exact_marco.npz")["marco_I"][:,:10]; Jn=J["nq_I"][:,:10]; tn=np.load(f"{T}/top3000all_bge-small_nq.npy",mmap_mode="r"); tm=np.load(f"{T}/top3000all_marco_marco.npy",mmap_mode="r")
for t in ("v1","v5","v6"): A[f"nq pgvector {t}"]=thin(np.load(f"{V}/bge-small__pgvector__{t}.npz")["nq_D_I"],tn,Jn)
for t in ("v1","v5"): A[f"marco pgvector {t}"]=thin(np.load(f"{V}/marco__pgvector__{t}.npz")["marco_D_I"],tm,JM)
A["nq white-box"]=thin(np.load(f"{T}/run_bge-small_M16_efc64_b0.npz")["nq_ef40_I"],tn,Jn)
for v in ("rand300k","pages300k"): z=np.load(f"{V}/x_pgvector__{v}.npz"); A[f"measured {v}: complete misses %"]=pc(hits(z["nq_D_I"],z["nq_truth"])==0)
for v,k_,K in (("rand300k","nq","nq_truth"),("pages300k","nq","nq_truth"),("marco300k_s0","marco","marco_truth"),("marco300k_s1","marco","marco_truth")):      # searches in the sample that miss their two closest passages: with ~2 closer passages missed, about 9 x 2 in the full collection
    z=np.load(f"{V}/x_pgvector__{v}.npz"); X2=z[K]; I2=z[f"{k_}_D_I"]; A[f"sample {v}: first two lost %"]=pc([int(b[0]) not in s_ and int(b[1]) not in s_ for b,s_ in zip(X2,(set(a.tolist()) for a in I2))])
out["A growth"]=A; print(json.dumps(A,indent=1),flush=True)
# ---- B
Bo={}
for q in ("triviaqa","popqa"):
    k=np.array(json.load(open(f"{B}/data/qsets/{q}__bge-small_answerable.json"))); X=J[f"{q}_I"][:,:10]
    for e in E:
        t=next(t for t in ("v6","v5") if os.path.exists(f"{V}/bge-small__{e}__{t}.npz") and f"{q}_EQ_I" in np.load(f"{V}/bge-small__{e}__{t}.npz").files); z=np.load(f"{V}/bge-small__{e}__{t}.npz"); s=one(z[f"{q}_D_S"]); D,U,Q=[lost(z[f"{q}_{x}_I"],X) for x in ("D","U512","EQ")]; r={}
        for nm,c in (("threshold of the whole set",z[f"{q}_cal"].astype(bool)),("threshold of the answerable questions",None)):
            if c is None: c=np.zeros(len(s),bool); c[rng.permutation(k)[:len(k)//2]]=True
            F=s<=np.quantile(s[c],.10); G=np.where(F,U,D); a,b=int((G&~Q)[k].sum()),int((Q&~G)[k].sum()); r[nm]={"repeated among answerable %":pc(F[k]),"guard %":pc(G[k]),"only guard, only uniform, p":[a,b,mcn(a,b)]}
        r["default %"]=pc(D[k]); r["uniform %"]=pc(Q[k]); r["n"]=len(k); Bo[f"{q} {e}"]=r; print(q,e,json.dumps(r),flush=True)
out["B answerable"]=Bo
# ---- C
R={}; [R.update({f"{d['emb']}|{q}|{d['engine']}":v for q,v in d["sets"].items()}) for e in E for em in ("bge-small","marco") for d in [json.load(open(f"{V}/rates_{em}__{e}.json"))]]; EQ=json.load(open(f"{V}/equal.json")); C={}
for em,q in (("bge-small","nq"),("marco","marco"),("bge-small","triviaqa"),("bge-small","popqa")):
    X=(J if em=="bge-small" else np.load(f"{T}/exact_marco.npz"))[f"{q}_I"][:,:10]
    for e in E:
        t=next((t for t in ("v6","v5","v1") if os.path.exists(f"{V}/{em}__{e}__{t}.npz") and f"{q}_EQ_I" in np.load(f"{V}/{em}__{e}__{t}.npz").files),None)
        if t is None: print("no",em,q,e); continue
        z=np.load(f"{V}/{em}__{e}__{t}.npz"); s=one(z[f"{q}_D_S"]); cal=z[f"{q}_cal"].astype(bool); D,U,Q=[lost(z[f"{q}_{x}_I"],X) for x in ("D","U512","EQ")]; rr={k_:v["per_second"] for k_,v in R[f"{em}|{q}|{e}"].items()}; cg=rr["default"]/rr["guard"]-1; cu=rr["default"]/rr["uniform"]; 
        try: g5=EQ[e]["rates"]; c5=g5["default"]/g5["effort 512"]
        except Exception: c5=None
        r={"default":pc(D),"uniform":[round(cu,2),pc(Q)],"512":pc(U)}
        for x in (.02,.05,.10,.15,.20,.30,.50): F=s<=np.quantile(s[cal],x); r[f"guard {int(100*x)}%"]=[round(1+cg*x/.10,2),pc(np.where(F,U,D))]
        C[f"{q} {e}"]=r; print(q,e,json.dumps(r),flush=True)
out["C shares"]=C; json.dump(out,open(f"{S}/round12.json","w"),indent=1); print("ROUND12_DONE")
