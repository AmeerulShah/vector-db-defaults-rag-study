"""The model reads five passages, the measures count ten. Does the picture hold when the losses are counted on the five passages the model reads? And how often do questions fail that the collection can answer? -> results/phaseS/top5.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; V=f"{B}/results/phaseV"; R=f"{B}/results/nq/"; Z=np.load(f"{S}/per_query.npz"); X=np.load(f"{S}/exact_top200.npz")["idx"][:,:10]; n=len(X); qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]; G=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; BD=("dflt","dfltrep1","dfltrep2")
hit=lambda I,J:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,J)])
def load(run):
    M=np.full((4,n),np.nan)
    for g,m in enumerate(G):
        a=json.load(open(f"{R}answers_{m}/{run}__k10.json"))
        for q,k in enumerate(qid):
            if k in a: M[g,q]=a[k]["contains"]
    return M
ex=load("exact__default"); H=np.where(~np.isnan(ex[0]))[0]; out={"first five":{},"answerable":{}}
for e in ("qdrant","weaviate","chroma","pgvector","milvus"):
    h10=np.stack([hit(Z[f"idx__{e}__{b}-efdef"],X)[H] for b in BD]); h5=np.stack([hit(Z[f"idx__{e}__{b}-efdef"][:,:5],X[:,:5])[H] for b in BD]); same=np.stack([(Z[f"idx__{e}__{b}-efdef"][:,:5]==X[:,:5]).all(1)[H] for b in BD]); ad=np.stack([load(f"{e}__{b}-efdef")[:,H] for b in BD]); ax=np.stack([ex[:,H]]*3); tot=float((ad-ax).sum()); r={"loss":-100*tot/ax.size}
    for k,m in (("0",h5==0),("1-2",(h5>0)&(h5<=2)),("3-4",(h5>2)&(h5<5)),("5",h5==5)):
        w=np.broadcast_to(m[:,None,:],ax.shape); r[k]={"n":int(m.sum()),"share %":100*float(m.mean()),"acc exact":100*float(ax[w].mean()) if m.any() else None,"acc default":100*float(ad[w].mean()) if m.any() else None,"share of the loss %":100*float(((ad-ax)*w).sum())/tot}
    f=h10<=5; r["failures (ten) whose first five passages are unchanged %"]=100*float(same[f].mean()); r["failures (ten) that lose at least three of the first five %"]=100*float((h5[f]<=2).mean()); r["questions whose first five changed %"]=100*float((~same).mean()); out["first five"][e]=r; print(e,json.dumps(r))
for emb in ("bge-small","minilm"):
    E=np.load(f"{B}/results/phaseT/exact_{emb}.npz")
    for q in ("nq","triviaqa","popqa"):
        A=json.load(open(f"{B}/data/qsets/{q}__{emb}_answerable.json")); A=np.array(sorted(map(int,A["answerable"] if isinstance(A,dict) else A)))
        for e in ("qdrant","weaviate","chroma","pgvector","milvus"):
            f=f"{V}/{emb}__{e}__v1.npz"
            if not os.path.exists(f): continue
            h=hit(np.load(f)[f"{q}_D_I"],E[f"{q}_I"][:,:10]); o=np.setdiff1d(np.arange(len(h)),A); out["answerable"][f"{emb}|{q}|{e}"]={"n answerable":len(A),"failures, answerable %":100*float((h[A]<=5).mean()),"failures, others %":100*float((h[o]<=5).mean()),"complete misses, answerable %":100*float((h[A]==0).mean())}; print(emb,q,e,out["answerable"][f"{emb}|{q}|{e}"])
json.dump(out,open(f"{S}/top5.json","w"),indent=1); print("TOP5_DONE")
