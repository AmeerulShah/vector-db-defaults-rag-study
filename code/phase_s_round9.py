"""Extra numbers, from stored results only. -> results/phaseS/round9.json
1. What a test on a sample would predict: mean loss per question by the pattern of missing passages (closest one missing or not, number missing among the five that are read; default builds of all products), applied to the lists of the samples and of the full collection; 95% intervals over questions.
2. NQ with the filter used for TriviaQA and PopQA (one of the 20 closest passages holds a reference answer).
3. Share of blind spots against the measure of Wang et al. with every threshold: difference of the root mean square errors with 95% intervals over questions, on NQ, TriviaQA and PopQA.
4. A guard that repeats 20% of the searches with effort 256 instead of 10% with effort 512 (about the same cost).
5. Where failed searches stop in the samples and in the full collection (pgvector): best score returned, and rank of that passage in the exact ranking of the same collection (200 ranks known for the full collection, ten for the samples)."""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; BD=("dflt","dfltrep1","dfltrep2"); o={}
P=np.load(f"{S}/per_query.npz"); ei=np.load(f"{S}/exact_top200.npz")["idx"][:,:10]; XB=np.load(f"{T}/exact_bge-small.npz"); Xb=XB["nq_I"][:,:10]; qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]; rows=json.load(open(f"{B}/data/qsets/nq.json")); H=np.array([j for j,r in enumerate(rows) if r["a"]]); pos={int(q):i for i,q in enumerate(H)}; nH=len(H)
lostm=lambda I,X:~(X[:,:,None]==np.asarray(I)[:,None,:]).any(2)      # question x rank of the exact list: not returned
old=lambda m,run:(lambda d:np.array([bool(d[qid[q]]["contains"]) for q in H],float))(json.load(open(f"{B}/results/nq/answers_{m}/{run}__k10.json"))); fj=lambda m,t,k,q="nq":f"{V}/answers_{m}/bge-small__{q}__{t}__{k}.json"; new=lambda m,t,k:(lambda d:np.array([d[str(int(q))]["ok"] for q in H],float))(json.load(open(fj(m,t,k))))
exo={m:old(m,"exact__default") for m in M}; bt=np.random.default_rng(7).integers(0,nH,(4000,nH)); W=np.stack([np.bincount(b,minlength=nH) for b in bt]).astype(np.float64); ci=lambda v:[float(x) for x in np.percentile(v,[2.5,97.5])]
D={(e,b):(lostm(P[f"idx__{e}__{b}-efdef"],ei)[H],np.mean([exo[m]-old(m,f"{e}__{b}-efdef") for m in M],0)) for e in E for b in BD}
# ---------- 1. pattern of loss
pat=lambda L:np.where(L[:,:5].any(1),L[:,:5].sum(1)+5*L[:,0],0)      # 0 nothing lost; 1-4 others lost; 6-10 closest and others lost
num=np.zeros((11,nH)); den=np.zeros((11,nH))
for L,d in D.values():
    p=pat(L)
    for k in range(11): num[k]+=np.where(p==k,d,0); den[k]+=(p==k)
tab=lambda w:(num@w)/np.maximum(den@w,1e-9); t0=tab(np.ones(nH)); print("loss by pattern, points",{k:round(100*float(v),1) for k,v in enumerate(t0) if den[k].sum()})
onehot=lambda p:np.stack([(p==k) for k in range(11)]).astype(float); cases={"full collection, three builds":np.mean([onehot(pat(D[("pgvector",b)][0])) for b in BD],0)}
for v in ("rand300k","pages300k"): z=np.load(f"{V}/x_pgvector__{v}.npz"); cases[v]=onehot(pat(lostm(z["nq_D_I"],z["nq_truth"][:,:10])[H]))
cases["both samples"]=(cases["rand300k"]+cases["pages300k"])/2; TB=np.stack([tab(w) for w in W]); r={}; bs={}
for k,C in cases.items(): bs[k]=100*np.einsum("bk,bk->b",TB,(W@C.T)/nH); r[k]=[100*float((C.mean(1)*t0).sum())]+ci(bs[k])
act=np.mean([D[("pgvector",b)][1] for b in BD],0); r["measured on the full collection"]=[100*float(act.mean())]+ci(100*(W@act)/nH); r["samples / full, predicted"]=[r["both samples"][0]/r["full collection, three builds"][0]]+ci(bs["both samples"]/bs["full collection, three builds"]); o["answer loss that a sample predicts, pgvector"]=r; print(json.dumps(r,indent=0))
sh=lambda C:100*C[6:].sum(0).mean(); r["blind spots among the questions with a reference answer, %"]={k:float(sh(C)) for k,C in cases.items()}; print(r["blind spots among the questions with a reference answer, %"])
# ---------- 2. NQ with the filter of the other sets
a=json.load(open(f"{B}/data/qsets/nq__bge-small_answerable.json")); f=np.array([pos[int(q)] for q in a if int(q) in pos]); r={"questions":len(f)}; kn=kd=0
for e in E:
    l=np.concatenate([D[(e,b)][1][f] for b in BD]); c=np.concatenate([D[(e,b)][0][f,0] for b in BD]); L=np.concatenate([D[(e,b)][0][f] for b in BD]); k=~c&L[:,:5].any(1); kn+=l[k].sum(); kd+=k.sum(); r[e]={"loss":100*float(l.mean()),"share of the net loss in blind spots %":100*float(l[c].sum()/l.sum())}
r["closest kept, other of the first five lost: loss, n"]=[100*float(kn/kd),int(kd)]; o["NQ, filtered like the other sets"]=r; print(json.dumps(r))
# ---------- 3. measures of search quality, difference of the errors
def compare(X,Y,w0,name):      # X: measure -> configurations x questions; Y: configurations x questions
    def err(x,y): a_=(x*y).sum(-1)/(x*x).sum(-1); return np.sqrt(((y-a_[...,None]*x)**2).mean(-1))
    n=Y.shape[1]; R=np.random.default_rng(7).integers(0,n,(4000,n)); G=np.stack([np.bincount(b,minlength=n) for b in R]).astype(np.float64)/n; yb=100*(G@Y.T); y=100*Y.mean(1); q={}; eb={}
    for k,x in X.items(): q[k]=float(err(100*x.mean(1),y)); eb[k]=err(100*(G@x.T),yb)
    th=[k for k in X if k.startswith("at most")]; best=w0 or min(th,key=lambda k:q[k]); q["best threshold"]=best
    q["best threshold minus blind spots"]=[q[best]-q["blind spots"]]+ci(eb[best]-eb["blind spots"]); q["0.2 minus blind spots"]=[q["at most 1"]-q["blind spots"]]+ci(eb["at most 1"]-eb["blind spots"]); q["average recall minus blind spots"]=[q["average recall"]-q["blind spots"]]+ci(eb["average recall"]-eb["blind spots"]); q["share of resamples in which blind spots beat every threshold"]=float((np.min([eb[k] for k in th],0)>eb["blind spots"]).mean()); o.setdefault("measures, difference of the errors",{})[name]=q; print(name,json.dumps({k:(round(v,3) if isinstance(v,float) else [round(x,3) for x in v] if isinstance(v,list) else v) for k,v in q.items()})); return best
def measures(Ls): return {"average recall":np.stack([L.mean(1) for L in Ls]),"blind spots":np.stack([L[:,0] for L in Ls]).astype(float)}|{f"at most {k}":np.stack([(~L).sum(1)<=k for L in Ls]).astype(float) for k in range(1,10)}
C=[(L,d) for L,d in D.values()]
for t in ("v1","v3"):
    X_={m:new(m,t,"exact") for m in M}
    for e in E:
        z=np.load(f"{V}/bge-small__{e}__{t}.npz"); A={}
        for k in ("D","EQ","U128","U256","U512"):
            if f"nq_{k}_I" in z.files and all(os.path.exists(fj(m,t,f"{e}_{k}")) for m in M): A[k]=np.array([new(m,t,f"{e}_{k}") for m in M]); C.append((lostm(z[f"nq_{k}_I"],Xb)[H],np.mean([X_[m]-A[k][i] for i,m in enumerate(M)],0)))
        fl=z["nq_G_F"] if t=="v1" else z["nq_D_S"]<json.load(open(f"{V}/bge-small__{e}__v3.json"))["threshold"]; C.append((lostm(np.where(fl[:,None],z["nq_U512_I"],z["nq_D_I"]),Xb)[H],np.mean([X_[m]-np.where(fl[H],A["U512"][i],A["D"][i]) for i,m in enumerate(M)],0)))
for I,k in ((np.load(f"{T}/run_bge-small_M16_efc64_b0.npz")["nq_ef40_I"],"wbgraph"),(np.load(f"{T}/ivf_bge-small_L1638_b0.npz")["nq_p24_I"],"wbcluster")): C.append((lostm(I,Xb)[H],np.mean([new(m,"v1","exact")-new(m,"v1",k) for m in M],0)))
best=compare(measures([c[0] for c in C]),np.stack([c[1] for c in C]),None,f"NQ, {len(C)} configurations")
for q in ("triviaqa","popqa"):
    J=XB[f"{q}_I"][:,:10]; M5=[m for m in M if all(os.path.exists(fj(m,"v1",k,s)) for s in ("triviaqa","popqa") for k in ["exact"]+[f"{e}_{x}" for e in E for x in ("D","U512")])]; ks=np.array(sorted(map(int,json.load(open(fj(M5[0],"v1","exact",q)))))); rd=lambda k:np.mean([(lambda d:np.array([d[str(int(i))]["ok"] for i in ks],float))(json.load(open(fj(m,"v1",k,q)))) for m in M5],0); ex=rd("exact"); C2=[]
    for e in E:
        z=np.load(f"{V}/bge-small__{e}__v1.npz"); d,u=rd(f"{e}_D"),rd(f"{e}_U512"); s=z[f"{q}_D_S"][:,0]; fl=s<np.quantile(s[z[f"{q}_cal"]],.10); LD,LU=lostm(z[f"{q}_D_I"],J)[ks],lostm(z[f"{q}_U512_I"],J)[ks]; C2+=[(LD,ex-d),(LU,ex-u),(np.where(fl[ks][:,None],LU,LD),ex-np.where(fl[ks],u,d))]
    compare(measures([c[0] for c in C2]),np.stack([c[1] for c in C2]),best,f"{q}, {len(C2)} configurations, {len(M5)} models")
# ---------- 4. more repeats at less effort
for q in ("nq","triviaqa","popqa"):
    J=XB[f"{q}_I"][:,:10]
    for e in E: z=np.load(f"{V}/bge-small__{e}__v1.npz"); b={k:lostm(z[f"{q}_{k}_I"],J)[:,0] for k in ("D","U256","U512")}; s=z[f"{q}_D_S"][:,0]; c=z[f"{q}_cal"]; g=lambda x,k:100*float(np.where(s<np.quantile(s[c],x),b[k],b["D"]).mean()); o.setdefault("guard: 10% at 512, 20% at 256",{}).setdefault(q,{})[e]=[g(.1,"U512"),g(.2,"U256")]
print(json.dumps(o["guard: 10% at 512, 20% at 256"]))
# ---------- 5. where failed searches stop
rank=lambda I,X:np.array([next((r+1 for r,i in enumerate(e.tolist()) if i in s),X.shape[1]+1) for s,e in ((set(a.tolist()),e) for a,e in zip(I,X))]); top=np.load(f"{S}/exact_top200.npz")["idx"]; R_={"full collection":[],"samples":[]}
for b in BD: I=P[f"idx__pgvector__{b}-efdef"]; m=lostm(I,ei)[:,0]; R_["full collection"].append((P[f"sims__pgvector__{b}-efdef"].max(1)[m],rank(I[m],top[m])))
for v in ("rand300k","pages300k"): z=np.load(f"{V}/x_pgvector__{v}.npz"); I,J=z["nq_D_I"],z["nq_truth"][:,:10]; m=lostm(I,J)[:,0]; R_["samples"].append((z["nq_D_S"][:,0][m],rank(I[m],J[m])))
for k,L_ in R_.items(): s_,r_=[np.concatenate([x[i] for x in L_]) for i in (0,1)]; o.setdefault("where failed searches stop, pgvector",{})[k]={"cases":len(s_),"best score, quartiles":[float(x) for x in np.percentile(s_,[25,50,75])],"rank of the best returned passage, quartiles":[float(x) for x in np.percentile(r_,[25,50,75])],"rank above 10, %":100*float((r_>10).mean())}
print(json.dumps(o["where failed searches stop, pgvector"])); json.dump(o,open(f"{S}/round9.json","w"),indent=1); print("ROUND9_DONE")
