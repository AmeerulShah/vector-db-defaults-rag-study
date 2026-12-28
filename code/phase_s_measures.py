"""Which measure of search quality tracks the answer loss? Every index configuration with answers on NQ (three default builds, fourth and fifth builds with several efforts and the guard, white-box graph and cluster index, an even control). -> results/phaseS/measures.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; BD=("dflt","dfltrep1","dfltrep2")
P=np.load(f"{S}/per_query.npz"); ei=np.load(f"{S}/exact_top200.npz")["idx"][:,:10]; Xb=np.load(f"{T}/exact_bge-small.npz")["nq_I"][:,:10]; qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]; rows=json.load(open(f"{B}/data/qsets/nq.json")); H=np.array([j for j,r in enumerate(rows) if r["a"]]); n=len(ei)
old=lambda m,run:(lambda d:np.array([bool(d[qid[q]]["contains"]) for q in H],float))(json.load(open(f"{B}/results/nq/answers_{m}/{run}__k10.json"))); fj=lambda m,t,k:f"{V}/answers_{m}/bge-small__nq__{t}__{k}.json"; new=lambda m,t,k:(lambda d:np.array([d[str(int(q))]["ok"] for q in H],float))(json.load(open(fj(m,t,k))))
lostmat=lambda I,X:np.array([[int(x) not in s for x in r] for r,s in ((X[q],set(I[q].tolist())) for q in range(n))])
C=[]      # name, lost matrix (questions x ten ranks), per-question loss (mean of models)
exo={m:old(m,"exact__default") for m in M}
for e in E:
    for b in BD: C.append((f"{e} default {b}",lostmat(P[f"idx__{e}__{b}-efdef"],ei),np.mean([exo[m]-old(m,f"{e}__{b}-efdef") for m in M],0)))
for t in ("v1","v3"):
    X_={m:new(m,t,"exact") for m in M}
    for e in E:
        z=np.load(f"{V}/bge-small__{e}__{t}.npz"); A={}
        for k in ("D","EQ","U128","U256","U512"):
            if f"nq_{k}_I" in z.files and all(os.path.exists(fj(m,t,f"{e}_{k}")) for m in M): A[k]=np.array([new(m,t,f"{e}_{k}") for m in M]); C.append((f"{e} {t} {k}",lostmat(z[f"nq_{k}_I"],Xb),np.mean([X_[m]-A[k][i] for i,m in enumerate(M)],0)))
        fl=z["nq_G_F"] if t=="v1" else z["nq_D_S"]<json.load(open(f"{V}/bge-small__{e}__v3.json"))["threshold"]; C.append((f"{e} {t} G",lostmat(np.where(fl[:,None],z["nq_U512_I"],z["nq_D_I"]),Xb),np.mean([X_[m]-np.where(fl[H],A["U512"][i],A["D"][i]) for i,m in enumerate(M)],0)))
W=np.load(f"{T}/run_bge-small_M16_efc64_b0.npz")["nq_ef40_I"]; IV=np.load(f"{T}/ivf_bge-small_L1638_b0.npz")["nq_p24_I"]
for nm,I,k in (("white-box graph",W,"wbgraph"),("cluster index",IV,"wbcluster")):
    ms=[m for m in M if os.path.exists(fj(m,"v1",k))]; C.append((nm,lostmat(I,Xb),np.mean([new(m,"v1","exact")-new(m,"v1",k) for m in ms],0)))
F={"1 - average recall (ten)":lambda L:L.mean(1),"1 - recall of the first five":lambda L:L[:,:5].mean(1),"closest lost":lambda L:L[:,0],"complete miss (all ten)":lambda L:L.all(1),"all of the first five lost":lambda L:L[:,:5].all(1),"recall below 0.2 (at most one of ten returned)":lambda L:(~L).sum(1)<=1,"at most two of ten returned":lambda L:(~L).sum(1)<=2,"at most five of ten returned":lambda L:(~L).sum(1)<=5,"closest and second lost":lambda L:L[:,0]&L[:,1],"first three lost":lambda L:L[:,:3].all(1),"most of the first five lost (3+)":lambda L:L[:,:5].sum(1)>=3}
F|={f"returned at most {k_} of ten":(lambda k_:lambda L:(~L).sum(1)<=k_)(k_) for k_ in range(1,10)}      # the measure of Wang et al. with every possible threshold
y=np.array([100*c[2].mean() for c in C]); fam=np.array([c[0].split()[0] for c in C]); out={"configurations":[[c[0],round(float(v),2)] for c,v in zip(C,y)],"measures":{}}; rk=lambda a:np.argsort(np.argsort(a)).astype(float)
def fit(x,y): a=float((x*y).sum()/(x*x).sum()); r=y-a*x; return a,float(np.sqrt((r**2).mean())),float(np.abs(r).max())
sel={"all":np.ones(len(C),bool),"defaults and two indexes":np.array([("default" in c[0]) or c[0] in ("white-box graph","cluster index") for c in C])}
for nm,f in F.items():
    x=np.array([100*np.asarray(f(c[1]),float)[H].mean() for c in C]); o={}
    for s,m in sel.items(): a,rm,mx=fit(x[m],y[m]); o[s]={"n":int(m.sum()),"points lost per 1%":round(a,3),"error (rms)":round(rm,3),"largest error":round(mx,2),"rank correlation":round(float(np.corrcoef(rk(x[m]),rk(y[m]))[0,1]),3),"r":round(float(np.corrcoef(x[m],y[m])[0,1]),3)}
    e_=np.zeros(len(y))      # leave one product out: factor fitted on the other configurations
    for f_ in sorted(set(fam)): t=fam==f_; a_=float((x[~t]*y[~t]).sum()/(x[~t]**2).sum()); e_[t]=y[t]-a_*x[t]
    o["error (rms), product left out"]=round(float(np.sqrt((e_**2).mean())),3); o["values"]=[round(float(v),3) for v in x]; o["graph, cluster"]=[round(float(x[-2]),2),round(float(x[-1]),2)]; out["measures"][nm]=o; print(f"{nm:36s}",json.dumps({k:v for k,v in o.items() if k!="values"}))
# question level: loss by what is lost among the five passages that the model reads, default builds
g=[(c[1][H],c[2]) for c in C if "default" in c[0]]; L=np.concatenate([a for a,_ in g]); d=np.concatenate([b for _,b in g]); qi=np.tile(np.arange(len(H)),len(g)); bt=np.random.default_rng(7).integers(0,len(H),(10000,len(H))); w_=np.stack([np.bincount(b,minlength=len(H)) for b in bt]).astype(np.float32)
def cib(m):      # 95% interval, resampling questions (a question brings all its builds and products)
    a=np.bincount(qi[m],weights=d[m],minlength=len(H)); c_=np.bincount(qi[m],minlength=len(H)).astype(float); v=100*(w_@a)/np.maximum(w_@c_,1); return [round(float(z),1) for z in np.percentile(v,[2.5,97.5])]
print("by number of the first five lost, closest kept / closest lost: n, loss per question, 95%")
for k in range(6):
    a=L[:,:5].sum(1)==k; r=[[int(m.sum()),int(len(set(qi[m].tolist()))),round(100*float(d[m].mean()),1),cib(m)] if m.any() else None for m in (a&~L[:,0],a&L[:,0])]; print("  ",k,r); out.setdefault("by number lost",{})[k]=r
m5=L[:,:5].any(1); out["cases with changed first five"]=[int(m5.sum()),len(d)]; k_=~L[:,0]&m5; out["closest kept, other of the first five lost: n, loss, 95%"]=[int(k_.sum()),round(100*float(d[k_].mean()),1),cib(k_)]; print(out["closest kept, other of the first five lost: n, loss, 95%"],out["cases with changed first five"]); json.dump(out,open(f"{S}/measures.json","w"),indent=1); print("MEASURES_DONE",len(C))
