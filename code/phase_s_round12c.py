"""Does the share of repeated searches (10%) decide who wins? The guard with shares of 2% to 30% against the uniform effort of the same cost, five products, four question sets, first builds (tag v1; stored lists for default effort, 128, 256 and 512).
Cost of a guard share: linear in the share, through the measured rates of the default search and of the 10% guard on this question set. Cost of a uniform effort: piecewise linear in the effort through the measured rates of the default, the equal-cost effort and effort 512. Blind spots of a uniform effort between the measured efforts: log-linear in the effort; the equal-cost effort of the later build enters scaled by the default of both builds. -> results/phaseS/round12c.json"""
import json, math, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; one=lambda s:np.array(s[:,0] if s.ndim==2 else s); pc=lambda v:100*float(np.mean(v)); lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)])
DE=dict(qdrant=100,weaviate=100,chroma=100,milvus=16,pgvector=40); EQ=json.load(open(f"{V}/equal.json")); TOP=lambda e:500 if e=="weaviate" else 512; SH=(.02,.05,.10,.15,.20,.30); R={}
for e in E:
    for em in ("bge-small","marco"): d=json.load(open(f"{V}/rates_{em}__{e}.json")); R.update({(em,q,e):{k:v["per_second"] for k,v in x.items()} for q,x in d["sets"].items()})
def ip(x,P,log=False):
    P=sorted(P); xs=[p[0] for p in P]; ys=[math.log(p[1]) if log else p[1] for p in P]; v=float(np.interp(x,xs,ys)); return math.exp(v) if log else v
out={}
for em,q in (("bge-small","nq"),("marco","marco"),("bge-small","triviaqa"),("bge-small","popqa")):
    X=np.load(f"{T}/exact_{em}.npz")[f"{q}_I"][:,:10]
    for e in E:
        z=np.load(f"{V}/{em}__{e}__v1.npz"); s=one(z[f"{q}_D_S"]); cal=z[f"{q}_cal"].astype(bool); b={k:lost(z[f"{q}_{k}_I"],X) for k in ("D","U128","U256","U512") if f"{q}_{k}_I" in z.files}; nw=next(np.load(f"{V}/{em}__{e}__{t}.npz") for t in ("v6","v5","v1") if os.path.exists(f"{V}/{em}__{e}__{t}.npz") and f"{q}_EQ_I" in np.load(f"{V}/{em}__{e}__{t}.npz").files)
        r=R[(em,q,e)]; c5=EQ[e]["per_second"]["D"]/EQ[e]["per_second"]["U512"]; ce=r["default"]/r["uniform"]; ef=EQ[e]["effort"]; cost=[(DE[e],1.0),(ef,ce),(TOP(e),max(c5,ce+.01))]
        U=[(DE[e],pc(b["D"])),(ef,pc(lost(nw[f"{q}_EQ_I"],X))*pc(b["D"])/pc(lost(nw[f"{q}_D_I"],X)))]+[(int(k[1:]) if k!="U512" else TOP(e),max(pc(b[k]),.02)) for k in b if k!="D"]; U=sorted({a:v for a,v in U}.items()); o={}
        for x in SH:
            F=s<=np.quantile(s[cal],x); g=pc(np.where(F,b["U512"],b["D"])); c=1+(r["default"]/r["guard"]-1)*x/.10; f=ip(c,[(k,a) for a,k in cost]); u=ip(f,U,True); o[f"{x:.2f}"]={"cost":round(c,2),"guard":round(g,2),"uniform effort of this cost":round(f),"uniform":round(u,2),"ratio":round(g/u,2)}
        out[f"{q} {e}"]=o; print(f"{q:9s}{e:9s}"," ".join(f"{k}:{v['ratio']:.2f}" for k,v in o.items()),"effort at 10%",o["0.10"]["uniform effort of this cost"],"efforts",[a for a,_ in U])
json.dump(out,open(f"{S}/round12c.json","w"),indent=1); print("ROUND12C_DONE")
