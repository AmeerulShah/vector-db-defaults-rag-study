"""Answers that turn wrong and answers that turn right when a product replaces exact search (NQ, three default builds, four models), inside and outside blind spots, with bootstrap intervals over questions. -> results/phaseS/gross.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; R=f"{B}/results/nq"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; BD=("dflt","dfltrep1","dfltrep2")
P=np.load(f"{S}/per_query.npz"); X=np.load(f"{S}/exact_top200.npz")["idx"][:,:10]; qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]; A0={m:json.load(open(f"{R}/answers_{m}/exact__default__k10.json")) for m in M}; H=[q for q,k in enumerate(qid) if k in A0[M[0]]]; n=len(H); ex=np.array([[A0[m][qid[q]]["contains"] for q in H] for m in M],float)
rng=np.random.default_rng(11); W=np.array([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(10000)],np.float32); o={"questions":n,"exact: correct answers %, mean of the models":100*float(ex.mean()),"exact: correct answers % by model":{m:100*float(v) for m,v in zip(M,ex.mean(1))}}
for e in E:
    lost=np.zeros(n); gain=np.zeros(n); lb=np.zeros(n); gb=np.zeros(n); five=np.zeros(n)
    for b in BD:
        I=P[f"idx__{e}__{b}-efdef"][H]; T=X[H]; bl=~(I==T[:,:1]).any(1); same=np.array([a.tolist()==t.tolist() for a,t in zip(I[:,:5],T[:,:5])])
        for i,m in enumerate(M):
            Z=json.load(open(f"{R}/answers_{m}/{e}__{b}-efdef__k10.json")); y=np.array([Z[qid[q]]["contains"] for q in H],float); l=(ex[i]>y); g=(ex[i]<y); lost+=l; gain+=g; lb+=l*bl; gb+=g*bl
    k=len(BD)*len(M); q=lambda v:[float(x) for x in np.percentile(v,[2.5,97.5])]; sl,sg,slb,sgb=[W@v for v in (lost,gain,lb,gb)]
    o[e]={"turn wrong, % of all questions":100*lost.sum()/k/n,"turn right, % of all questions":100*gain.sum()/k/n,"net loss, points":100*(lost.sum()-gain.sum())/k/n,"turn wrong, part in blind spots %":[100*lb.sum()/lost.sum()]+q(100*slb/sl),"net loss, part in blind spots %":[100*(lb.sum()-gb.sum())/(lost.sum()-gain.sum())]+q(100*(slb-sgb)/(sl-sg)),"outside blind spots: turn wrong, turn right, % of all questions":[100*(lost-lb).sum()/k/n,100*(gain-gb).sum()/k/n],"inside: turn wrong, turn right":[100*lb.sum()/k/n,100*gb.sum()/k/n]}
    print(e,{a:([round(x,1) for x in v] if isinstance(v,list) else round(v,2)) for a,v in o[e].items()})
print({k:v for k,v in o.items() if "exact" in k}); json.dump(o,open(f"{S}/gross.json","w"),indent=1); print("GROSS_DONE")
