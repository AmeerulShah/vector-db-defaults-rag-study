"""Check of phase_s_measures.py on question sets that were not used to pick a measure: TriviaQA and PopQA, questions that the collection can answer, mean of all models that answered every list of the first builds (v1). Configurations: every product at the default, at effort 512, with the guard (10% and own share); with one model only (Llama 3.2 3B) also the second builds (v5) with the uniform effort of the same cost. -> results/phaseS/measures2.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; TAU=.10; out={}
X=np.load(f"{T}/exact_bge-small.npz"); fj=lambda m,t,k,q:f"{V}/answers_{m}/bge-small__{q}__{t}__{k}.json"; M5=[m for m in ("qwen25-3b","qwen25-7b","llama32-3b","phi4-mini") if all(os.path.exists(fj(m,"v1",k,q)) for q in ("triviaqa","popqa") for k in ["exact"]+[f"{e}_{x}" for e in E for x in ("D","U512")])]; TG=("v1","v5") if len(M5)==1 else ("v1",); print("models",M5); one=lambda s:np.array(s[:,0] if s.ndim==2 else s)
def own(s,g):
    i=np.argsort(s,kind="stable"); k=len(i)*.05
    for t in range(20):
        if g[i[int(round(t*k)):int(round((t+1)*k))]].mean()<TAU: return 5*(t+1)
    return 100
F={"1 - average recall (ten)":lambda L:L.mean(1),"1 - recall of the first five":lambda L:L[:,:5].mean(1),"closest lost":lambda L:L[:,0],"complete miss (all ten)":lambda L:L.all(1),"all of the first five lost":lambda L:L[:,:5].all(1),"recall below 0.2 (at most one of ten returned)":lambda L:(~L).sum(1)<=1,"at most two of ten returned":lambda L:(~L).sum(1)<=2,"at most five of ten returned":lambda L:(~L).sum(1)<=5,"closest and second lost":lambda L:L[:,0]&L[:,1],"first three lost":lambda L:L[:,:3].all(1),"most of the first five lost (3+)":lambda L:L[:,:5].sum(1)>=3}
F|={f"returned at most {k_} of ten":(lambda k_:lambda L:(~L).sum(1)<=k_)(k_) for k_ in range(1,10)}      # the measure of Wang et al. with every possible threshold
rk=lambda a:np.argsort(np.argsort(a)).astype(float)
for q in ("triviaqa","popqa"):
    J=X[f"{q}_I"][:,:10]; C=[]
    for t in TG:
        for e in E:
            p=f"{V}/bge-small__{e}__{t}.npz"
            if not os.path.exists(p) or not all(os.path.exists(fj(M5[0],t,k,q)) for k in ("exact",f"{e}_D",f"{e}_U512")): continue
            z=np.load(p); ks=np.array(sorted(map(int,json.load(open(fj(M5[0],t,"exact",q)))))); rd=lambda k:np.mean([(lambda d:np.array([d[str(int(i))]["ok"] for i in ks],float))(json.load(open(fj(m,t,k,q)))) for m in M5],0); A={k:rd(k if k=="exact" else f"{e}_{k}") for k in ("exact","D","U512")}
            if f"{q}_EQ_I" in z.files and os.path.exists(fj(M5[0],t,f"{e}_EQ",q)): A["EQ"]=rd(f"{e}_EQ")
            s=one(z[f"{q}_D_S"]); cal=z[f"{q}_cal"]; g=one(z[f"{q}_U512_S"])>s+1e-6; sh=own(s[cal],g[cal]); lm=lambda I:np.array([[int(x) not in w for x in r] for r,w in ((J[i],set(I[i].tolist())) for i in ks)])
            for k in ("D","U512","EQ"):
                if k in A: C.append((f"{e} {t} {k}",lm(z[f"{q}_{k}_I"]),A["exact"]-A[k]))
            for nm,x in (("G",.10),("S",sh/100)):
                f=s<=np.quantile(s[cal],x) if x<1 else np.ones(len(s),bool); C.append((f"{e} {t} {nm}",lm(np.where(f[:,None],z[f"{q}_U512_I"],z[f"{q}_D_I"])),A["exact"]-np.where(f[ks],A["U512"],A["D"])))
    y=np.array([100*c[2].mean() for c in C]); o={"n":len(C),"questions":int(len(C[0][2])),"models":M5,"loss":[[c[0],round(float(v),2)] for c,v in zip(C,y)]}
    for nm,f in F.items():
        x=np.array([100*np.asarray(f(c[1]),float).mean() for c in C]); a=float((x*y).sum()/(x*x).sum()); r=y-a*x; o[nm]={"points lost per 1%":round(a,3),"error (rms)":round(float(np.sqrt((r**2).mean())),3),"r":round(float(np.corrcoef(x,y)[0,1]),3),"rank correlation":round(float(np.corrcoef(rk(x),rk(y))[0,1]),3),"values":[round(float(v),2) for v in x]}; print(q,f"{nm:36s}",{k:v for k,v in o[nm].items() if k!="values"})
    # loss per question by the number of the first five lost
    L=np.concatenate([c[1] for c in C if c[0].endswith(" D")]); d=np.concatenate([c[2] for c in C if c[0].endswith(" D")])
    o["by number lost"]={k:[[int(m.sum()),round(100*float(d[m].mean()),1)] if m.any() else None for m in ((L[:,:5].sum(1)==k)&~L[:,0],(L[:,:5].sum(1)==k)&L[:,0])] for k in range(6)}; print(q,"by number of the first five lost: closest kept, closest lost",o["by number lost"]); m=~L[:,0]&L[:,:5].any(1); o["closest kept, some of the first five lost: n, loss"]=[int(m.sum()),round(100*float(d[m].mean()),2)]; print("   closest kept, some of the first five lost",o["closest kept, some of the first five lost: n, loss"]); out[q]=o
json.dump(out,open(f"{S}/measures2.json","w"),indent=1); print("MEASURES2_DONE")
