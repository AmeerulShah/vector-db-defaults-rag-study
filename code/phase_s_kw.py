"""Keyword search and blind spots: in how many blind spots does a keyword search (kw_all.py) return the closest passage among its ten? Three default builds per product, NQ. -> results/phaseS/kw.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; BD=("dflt","dfltrep1","dfltrep2")
P=np.load(f"{S}/per_query.npz"); X=np.load(f"{S}/exact_top200.npz")["idx"][:,:10]; K=np.load(f"{B}/results/phaseV/kw_all.npz"); I=K["I"]; n=len(X); has=(I==X[:,:1]).any(1); some=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,X)]); rng=np.random.default_rng(0); o={"questions":n,"median ms":float(np.median(K["ms"])),"all questions: closest passage in the keyword result %":100*float(has.mean()),"all questions: closest ten found %":10*float(some.mean())}
for e in E:
    b=np.array([~(P[f"idx__{e}__{x}-efdef"]==X[:,:1]).any(1) for x in BD]); z=np.array([[not(set(a.tolist())&set(c.tolist())) for a,c in zip(P[f"idx__{e}__{x}-efdef"],X)] for x in BD]); f=lambda m:100*float(np.mean([has[r].mean() for r in m])); w=b.sum(0); v=[]
    for _ in range(10000): c=rng.integers(0,n,n); v.append(100*(w[c]*has[c]).sum()/w[c].sum())
    o[e]={"blind spots whose closest passage the keyword search returns %":f(b),"95%":[float(x) for x in np.percentile(v,[2.5,97.5])],"complete misses with the closest passage in the keyword result %":f(z),"complete misses with any of the ten closest %":100*float(np.mean([(some[r]>0).mean() for r in z]))}
json.dump(o,open(f"{S}/kw.json","w"),indent=1); print(json.dumps(o,indent=0)); print("KW_ANALYSIS_DONE")
