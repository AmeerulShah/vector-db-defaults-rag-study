"""Do the relevance labels of the benchmark agree? Share of questions with a labeled passage among the ten returned: exact search against each product, by how many of the exact top ten the product returned. -> results/phaseS/labels.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; Z=np.load(f"{S}/per_query.npz"); X=np.load(f"{S}/exact_top200.npz")["idx"][:,:10]; q=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]; R=json.load(open(f"{B}/data/nq/qrels.json")); need={d for v in R.values() for d in v}; ids=json.load(open(f"{B}/data/nq/corpus_ids.json")); pos={d:i for i,d in enumerate(ids) if d in need}; L=[{pos[d] for d in R[k] if d in pos} for k in q]; out={}
lab=lambda I:np.array([bool(set(a.tolist())&l) for a,l in zip(I,L)]); ex=lab(X); out["exact, all questions %"]=100*float(ex.mean())
for e in ("qdrant","weaviate","chroma","pgvector","milvus"):
    r={}; H=[];A=[]
    for b in ("dflt","dfltrep1","dfltrep2"): I=Z[f"idx__{e}__{b}-efdef"]; H.append([len(set(a.tolist())&set(c.tolist())) for a,c in zip(I,X)]); A.append(lab(I))
    H,A=np.array(H),np.array(A); E3=np.stack([ex]*3); r["all: exact, product %"]=[100*float(E3.mean()),100*float(A.mean())]
    for k,m in (("complete miss",H==0),("partial miss",(H>0)&(H<=5)),("near miss",(H>5)&(H<10)),("perfect",H==10)): r[k]={"n":int(m.sum()),"exact %":100*float(E3[m].mean()),"product %":100*float(A[m].mean())} if m.any() else {"n":0}
    out[e]=r; print(e,json.dumps(r))
json.dump(out,open(f"{S}/labels.json","w"),indent=1); print("exact all",out["exact, all questions %"])
