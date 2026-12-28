"""How well do the scores of the first result tell blind spots from other questions, on every question set? Best match score; gap between the first and the tenth score; share of the blind spots among the lowest 10%. -> results/phaseS/auc.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; out={}
lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)])
def auc(p,q): a=np.concatenate([p,q]).astype(float); u,i,c=np.unique(a,return_inverse=True,return_counts=True); r=(np.cumsum(c)-(c-1)/2)[i]; return 100*float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(q)))
for em,qs in (("bge-small",("nq","triviaqa","popqa")),("marco",("marco",)),("minilm",("nq","triviaqa","popqa"))):
    X=np.load(f"{T}/exact_{em}.npz")
    for q in qs:
        J=X[f"{q}_I"][:,:10]
        for e in E:
            for t in ("v1","v5","v6"):
                p=f"{V}/{em}__{e}__{t}.npz"
                if not os.path.exists(p): continue
                z=np.load(p)
                if f"{q}_D_I" not in z.files: continue
                b=lost(z[f"{q}_D_I"],J); s=z[f"{q}_D_S"]; f=s[:,0]<=np.quantile(s[:,0],.10); r={"blind %":100*float(b.mean()),"auc best score":auc(-s[b,0],-s[~b,0]),"auc gap 1-10":auc(-(s[b,0]-s[b,9]),-(s[~b,0]-s[~b,9])) if s.shape[1]>9 else float("nan"),"blind spots in the lowest 10% of the scores, %":100*float((f&b).sum()/b.sum()),"lowest 10%: blind, %":100*float(b[f].mean())}
                out.setdefault(f"{em}|{q}",{}).setdefault(e,{})[t]=r; print(em,q,e,t,{k:round(v,1) for k,v in r.items()})
json.dump(out,open(f"{B}/results/phaseS/auc.json","w"),indent=1); print("AUC_DONE")
