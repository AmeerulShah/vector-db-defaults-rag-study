"""Phase S3: guard simulated from stored runs. Rule: re-search (at high effort) only the queries whose best returned score is lowest.
Recall + answers (stored answers of the high-effort run replace the default ones for flagged queries). Held-out: threshold set on half A, tested on half B."""
import json, os, random
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseS"; R=f"{B}/results/nq/"
P=np.load(f"{O}/per_query.npz"); X=np.load(f"{O}/exact_top200.npz"); ei=X["idx"]; n=len(ei)
qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]
G=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]
A=lambda g,r:json.load(open(f"{R}answers_{g}/{r}__k10.json"))
def rec(name): I=P[f"idx__{name}"]; return np.array([len(set(I[q])&set(ei[q][:10]))/10 for q in range(n)])
def acc(run):
    M=np.full((len(G),n),np.nan)
    for gi,g in enumerate(G):
        a=A(g,run)
        for q,k in enumerate(qid):
            if k in a: M[gi,q]=a[k]["contains"]
    return np.nanmean(M,0) if False else M.mean(0)   # per-question mean over 4 generators, nan if unanswerable
ex=acc("exact__default"); hasA=~np.isnan(ex); print("questions with gold answers",hasA.sum(),"exact acc",round(100*ex[hasA].mean(),2))
qs=sorted(range(n),key=lambda i:qid[i]); random.Random(0).shuffle(qs); H=np.zeros(n,bool); H[qs[n//2:]]=True   # held-out half
E=["qdrant","weaviate","chroma","pgvector","milvus"]; out={}
for e in E:
    d,h=f"{e}__dflt-efdef",f"{e}__dflt-ef512"; rd,rh=rec(d),rec(h); s=P[f"sims__{d}"].max(1); ad,ah=acc(d),acc(h)
    o={"default_recall":round(rd.mean(),4),"ef512_recall":round(rh.mean(),4),"default_loss_pts":round(100*(ad-ex)[hasA].mean(),2),"ef512_loss_pts":round(100*(ah-ex)[hasA].mean(),2),"guard":{}}
    for p in (0,2,5,8,10,15,20,30,50,100):
        t=np.quantile(s[~H],p/100) if p else -9
        fl=(s<=t); m=H   # threshold from half A, evaluated on half B
        r=np.where(fl,rh,rd); a=np.where(fl,ah,ad)
        bad=rd<=.5; ma=m&hasA
        o["guard"][p]={"flag%":round(100*fl[m].mean(),1),"recall":round(r[m].mean(),4),"fail<=.5 left":int((r[m]<=.5).sum()),"of":int(bad[m].sum()),"caught%":round(100*(fl&bad)[m].sum()/max(1,bad[m].sum()),1),"loss_pts":round(100*(a-ex)[ma].mean(),2)}
    out[e]=o; print("\n",e,{k:v for k,v in o.items() if k!="guard"}); [print("  p",p,v) for p,v in o["guard"].items()]
json.dump(out,open(f"{O}/guard.json","w"),indent=1)
