"""The second search as a metamorphic test: more effort must not find a better best match. Share of the blind spots that a second search with effort 128, 256 or 512 exposes, over all questions of a set; false alarms (the first search had returned the closest passage). -> results/phaseS/meta.json"""
import glob, json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; out={}
lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)]); one=lambda s:np.array(s[:,0] if s.ndim==2 else s)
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
                b=lost(z[f"{q}_D_I"],J); s=one(z[f"{q}_D_S"]); r={}
                for k in ("U128","U256","U512"):
                    if f"{q}_{k}_I" in z.files: g=one(z[f"{q}_{k}_S"])>s+1e-6; r[k]={"exposed %":100*float((g&b).sum()/b.sum()),"false alarms":int((g&~b).sum()),"alarms":int(g.sum())}
                r["blind"]=int(b.sum()); out.setdefault(f"{em}|{q}",{}).setdefault(e,{})[t]=r; print(em,q,e,t,r["blind"],{k:(round(v["exposed %"],1),v["false alarms"]) for k,v in r.items() if k!="blind"})
json.dump(out,open(f"{B}/results/phaseS/meta.json","w"),indent=1); print("META_DONE")
