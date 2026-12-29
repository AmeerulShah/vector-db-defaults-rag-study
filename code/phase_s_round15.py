"""Guard and uniform effort of the same cost on the questions that the collection can answer: threshold set on a random half of these questions (100 random halves), evaluated on all of them; difference with 95% interval over questions; exact McNemar test for each half, Holm over the eight cases (Weaviate not counted). Also: share of the searches with a changed top five whose closest passage is lost, and their share of the net loss. -> results/phaseS/round15.json"""
import json, os
from math import comb
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; X=np.load(f"{T}/exact_bge-small.npz"); one=lambda s:np.array(s[:,0] if s.ndim==2 else s); lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)]); rng=np.random.default_rng(15); out={}
def mcn(b,c): m=b+c; return 1.0 if m==0 else min(1.0,2*sum(comb(m,i) for i in range(min(b,c)+1))/2**m)
P={}
for q in ("triviaqa","popqa"):
    k=np.array(json.load(open(f"{B}/data/qsets/{q}__bge-small_answerable.json"))); J=X[f"{q}_I"][:,:10]; W=rng.integers(0,len(k),(4000,len(k)))
    for e in E:
        z=next(np.load(f) for f in (f"{V}/bge-small__{e}__{t}.npz" for t in ("v6","v5")) if os.path.exists(f) and f"{q}_EQ_I" in np.load(f).files); s=one(z[f"{q}_D_S"])[k]; D,U,Q=[lost(z[f"{q}_{x}_I"],J)[k].astype(float) for x in ("D","U512","EQ")]; G=np.zeros((100,len(k)))
        for i in range(100): c=rng.permutation(len(k))[:len(k)//2]; G[i]=np.where(s<=np.quantile(s[c],.10),U,D)
        g=G.mean(0); d=g-Q; ps=[mcn(int(((a==1)&(Q==0)).sum()),int(((a==0)&(Q==1)).sum())) for a in G]; P[q,e]=ps
        out[f"{q} {e}"]={"n":len(k),"default %":100*D.mean(),"guard %":100*g.mean(),"uniform %":100*Q.mean(),"guard minus uniform":100*d.mean(),"95%":[100*float(v) for v in np.percentile(d[W].mean(1),[2.5,97.5])],"p, median and range":[float(np.median(ps)),min(ps),max(ps)]}
ks=[k for k in P if k[1]!="weaviate"]; sig={k:0 for k in ks}
for i in range(100):
    o=sorted(ks,key=lambda k:P[k][i]); run=0
    for r,k in enumerate(o): run=max(run,(len(ks)-r)*P[k][i]); sig[k]+=run<.05
for k in ks: out[" ".join(k)]["significant in % of the random halves (Holm)"]=sig[k]
for k,v in out.items(): print(k,{a:([round(x,4) for x in b] if isinstance(b,list) else round(b,1)) for a,b in v.items()})
bn=json.load(open(f"{S}/measures.json"))["by number lost"]; lo=[v[1] for v in bn.values() if v[1]]; ke=[v[0] for k,v in bn.items() if v[0] and k!="0"]; a=sum(v[0] for v in lo); b=sum(v[0] for v in ke); la=sum(v[0]*v[2] for v in lo); lb=sum(v[0]*v[2] for v in ke); out["changed top five"]={"closest lost, share of searches %":100*a/(a+b),"share of the net loss %":100*la/(la+lb),"searches":[a,b]}; print(out["changed top five"]); json.dump(out,open(f"{S}/round15.json","w"),indent=1); print("ROUND15_DONE")
