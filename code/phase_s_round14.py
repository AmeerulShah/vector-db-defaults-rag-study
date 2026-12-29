"""Random loading order in all five products (load_only_shuffled.py, run_pg_extra.py shuffled): share of blind spots, share of the old blind spots (default order) that recur, share of equally hard questions that fail (matched on the similarity of the tenth closest passage). NQ: against the three default builds; TriviaQA, PopQA: against the builds v1 and v5. -> results/phaseS/round14.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; X=np.load(f"{T}/exact_bge-small.npz"); P=np.load(f"{S}/per_query.npz"); e2=np.load(f"{S}/exact_top200.npz"); ex=e2["idx"][:,:10]; s10=e2["sim"][:,9]; out={}
lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)]); pc=lambda v:100*float(np.mean(v))
o=np.argsort(s10,kind="stable"); rk=np.empty(len(o),int); rk[o]=np.arange(len(o)); rng=np.random.default_rng(14); W=rng.integers(0,len(o),(4000,len(o)))
for e in E:
    f=f"{V}/x_{e}__shuffled.npz"
    if not os.path.exists(f): print(e,"no run"); continue
    z=np.load(f); r={}; sh=lost(z["nq_D_I"],ex); old=[lost(P[f"idx__{e}__{b}-efdef"],ex) for b in ("dflt","dfltrep1","dfltrep2")]; same=[]; hard=[]
    for a in old:
        ok=np.where(~a[o])[0]; hard.append(np.mean([sh[o[ok[max(0,np.searchsorted(ok,rk[q])-5):np.searchsorted(ok,rk[q])+5]]].mean() for q in np.where(a)[0]]))
        same+=[(a&b).sum()/a.sum() for b in old if b is not a]
    b=[np.mean([(sh[w]&a[w]).sum()/a[w].sum() for a in old]) for w in W]; r["nq"]={"blind %":pc(sh),"blind, default order %":pc([a.mean() for a in old]),"recall":float(np.mean([len(set(a.tolist())&set(c.tolist()))/10 for a,c in zip(z["nq_D_I"],ex)])),"complete misses %":pc([not set(a.tolist())&set(c.tolist()) for a,c in zip(z["nq_D_I"],ex)]),"old blind spots that recur %":pc([(sh&a).sum()/a.sum() for a in old]),"95%":[100*float(v) for v in np.percentile(b,[2.5,97.5])],"same order %":pc(same),"equally hard questions %":pc(hard)}
    for q in ("triviaqa","popqa"):
        if f"{q}_D_I" not in z.files: continue
        J=X[f"{q}_I"][:,:10]; s=lost(z[f"{q}_D_I"],J); v=[lost(np.load(f"{V}/bge-small__{e}__{t}.npz")[f"{q}_D_I"],J) for t in ("v1","v5")]; r[q]={"blind %":pc(s),"old blind spots that recur %":pc([(s&a).sum()/a.sum() for a in v]),"same order %":pc([(v[0]&v[1]).sum()/a.sum() for a in v])}
    out[e]=r; print(e,json.dumps({q:{k:([round(y,1) for y in x] if isinstance(x,list) else round(x,3 if k=="recall" else 1)) for k,x in d.items()} for q,d in r.items()}))
json.dump(out,open(f"{S}/round14.json","w"),indent=1); print("ROUND14_DONE",len(out))
