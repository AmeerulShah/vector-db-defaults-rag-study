"""The similarity ratio of Dimitropoulos and Mamoulis (arXiv 2606.04522) as a predictor of the answer loss, on the same configurations as phase_s_measures.py (NQ) and phase_s_measures2.py (TriviaQA, PopQA): mean over the ranks of returned / exact similarity (cosine), and exact / returned distance (Euclidean). -> results/phaseS/round12b.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; BD=("dflt","dfltrep1","dfltrep2"); one=lambda s:np.array(s[:,0] if s.ndim==2 else s)
X=np.load(f"{T}/exact_bge-small.npz"); P=np.load(f"{S}/per_query.npz"); rows=json.load(open(f"{B}/data/qsets/nq.json")); H=np.array([j for j,r in enumerate(rows) if r["a"]]); LJ={}; Y={}
C=[]                                              # NQ: name, returned ids; order and losses as in measures.json
for e in E: C+=[(f"{e} default {b}",P[f"idx__{e}__{b}-efdef"]) for b in BD]
fj=lambda m,t,k:f"{V}/answers_{m}/bge-small__nq__{t}__{k}.json"
for t in ("v1","v3"):
    for e in E:
        z=np.load(f"{V}/bge-small__{e}__{t}.npz")
        C+=[(f"{e} {t} {k}",z[f"nq_{k}_I"]) for k in ("D","EQ","U128","U256","U512") if f"nq_{k}_I" in z.files and all(os.path.exists(fj(m,t,f"{e}_{k}")) for m in M)]
        fl=z["nq_G_F"] if t=="v1" else z["nq_D_S"]<json.load(open(f"{V}/bge-small__{e}__v3.json"))["threshold"]; C.append((f"{e} {t} G",np.where(fl[:,None],z["nq_U512_I"],z["nq_D_I"])))
C+=[("white-box graph",np.load(f"{T}/run_bge-small_M16_efc64_b0.npz")["nq_ef40_I"]),("cluster index",np.load(f"{T}/ivf_bge-small_L1638_b0.npz")["nq_p24_I"])]
ms=json.load(open(f"{S}/measures.json")); assert [c[0] for c in C]==[c[0] for c in ms["configurations"]],"configurations differ"; LJ["nq"]=[(c[1][H]) for c in C]; Y["nq"]=np.array([c[1] for c in ms["configurations"]]); KS={"nq":H}
m2=json.load(open(f"{S}/measures2.json"))
for q in ("triviaqa","popqa"):
    ks=np.array(json.load(open(f"{B}/data/qsets/{q}__bge-small_answerable.json"))); a1=json.load(open(f"{V}/answers_qwen25-3b/bge-small__{q}__v1__exact.json")); ks=np.array(sorted(map(int,a1))); L=[]; nm=[c[0] for c in m2[q]["loss"]]
    for n_ in nm:
        e,t,k=n_.split(); z=np.load(f"{V}/bge-small__{e}__{t}.npz"); s=one(z[f"{q}_D_S"]); cal=z[f"{q}_cal"]
        if k in ("G","S"):
            if k=="G": x=.10
            else:
                g=one(z[f"{q}_U512_S"])>s+1e-6; i=np.argsort(s[cal],kind="stable"); kk=len(i)*.05; x=next((5*(t_+1) for t_ in range(20) if g[cal][i[int(round(t_*kk)):int(round((t_+1)*kk))]].mean()<.10),100)/100
            f=s<=np.quantile(s[cal],x) if x<1 else np.ones(len(s),bool); I=np.where(f[:,None],z[f"{q}_U512_I"],z[f"{q}_D_I"])
        else: I=z[f"{q}_{k}_I"]
        L.append(I[ks])
    LJ[q]=L; Y[q]=np.array([c[1] for c in m2[q]["loss"]]); KS[q]=ks
u=np.unique(np.concatenate([I[I>=0].ravel() for L in LJ.values() for I in L])); print("passages",len(u),flush=True); co=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); vec=np.empty((len(u),co.shape[1]),np.float32)
for s in range(0,len(u),2000): vec[s:s+2000]=co[u[s:s+2000]]
out={}
for q,L in LJ.items():
    Q=np.load(f"{B}/data/qsets/{q}__bge-small.npy")[KS[q]].astype(np.float32); ex=X[f"{q}_S"][KS[q]][:,:10]; o={}; r={}
    for I in L:
        p=np.searchsorted(u,np.where(I>=0,I,u[0])); s=np.einsum("nkd,nd->nk",vec[p],Q); s[I<0]=0; s=-np.sort(-s,1); d=np.sqrt(np.maximum(2-2*s,1e-9)); de=np.sqrt(np.maximum(2-2*ex,1e-9))
        for k in (5,10): r.setdefault(f"1 - similarity ratio @{k}",[]).append(100*float(1-(s[:,:k]/ex[:,:k]).mean())); r.setdefault(f"1 - 1/distance ratio @{k}",[]).append(100*float((1-1/(d[:,:k]/de[:,:k]).mean(1)).mean()))
    y=Y[q]
    for nm,x in r.items(): x=np.array(x); a=float((x*y).sum()/(x*x).sum()); w=y-a*x; o[nm]={"error (rms)":round(float(np.sqrt((w**2).mean())),3),"r":round(float(np.corrcoef(x,y)[0,1]),3),"graph, cluster":[round(float(v),3) for v in x[-2:]],"values":[round(float(v),4) for v in x]}
    out[q]=o; print(q,len(y),json.dumps(o),flush=True)
for q,src in (("nq",{k:v["all"]["error (rms)"] for k,v in ms["measures"].items()}),("triviaqa",{k:v["error (rms)"] for k,v in m2["triviaqa"].items() if isinstance(v,dict) and "error (rms)" in v}),("popqa",{k:v["error (rms)"] for k,v in m2["popqa"].items() if isinstance(v,dict) and "error (rms)" in v})): print(q,{k:src[k] for k in ("1 - average recall (ten)","1 - recall of the first five","closest lost","complete miss (all ten)","recall below 0.2 (at most one of ten returned)","at most five of ten returned","returned at most 4 of ten") if k in src})
json.dump(out,open(f"{S}/round12b.json","w"),indent=1); print("ROUND12B_DONE")
