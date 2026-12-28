"""Phase S8: if a question fails in one build, how likely does it fail in the next build or in another product? (failure = at most half of the true top-10 found)"""
import json, os, itertools
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); P=np.load(f"{B}/results/phaseS/per_query.npz"); ei=np.load(f"{B}/results/phaseS/exact_top200.npz")["idx"][:,:10]; n=len(ei); E=["qdrant","weaviate","chroma","pgvector","milvus"]
rec=lambda I,T:np.array([len(set(a)&set(b))/10 for a,b in zip(I,T)]); F={e:[rec(P[f"idx__{e}__{b}-efdef"],ei)<=.5 for b in ("dflt","dfltrep1","dfltrep2")] for e in E}; out={"rebuild":{},"product":{},"library":{}}
rep=lambda L:float(np.mean([(a&b).sum()/a.sum() for a,b in itertools.permutations(L,2)]))
rng=np.random.default_rng(1)
def boot(L):
    v=[]
    for _ in range(1000):
        i=rng.integers(0,n,n); v.append(np.mean([(a[i]&b[i]).sum()/max(1,a[i].sum()) for a,b in itertools.permutations(L,2)]))
    return [round(100*float(x),1) for x in np.percentile(v,[2.5,97.5])]
for e in E: b=float(np.mean([f.mean() for f in F[e]])); r=rep(F[e]); out["rebuild"][e]={"base_rate%":round(100*b,2),"fails_again%":round(100*r,1),"ci":boot(F[e]),"times_more_likely":round(r/b,1)}
for a,b in itertools.permutations(E,2): r=(F[a][0]&F[b][0]).sum()/F[a][0].sum(); out["product"][f"{a}->{b}"]=[round(100*float(r),1),round(100*float(F[b][0].mean()),2),round(float(r/F[b][0].mean()),1)]
X=np.load(f"{B}/results/phaseT/exact_bge-small.npz"); W={q:[rec(np.load(f"{B}/results/phaseT/run_bge-small_M16_efc64_b{i}.npz")[f"{q}_ef40_I"],X[f"{q}_I"][:,:10])<=.5 for i in range(3)] for q in ("nq","triviaqa","popqa")}
for q in W: b=float(np.mean([f.mean() for f in W[q]])); r=rep(W[q]); out["library"][q]={"base_rate%":round(100*b,2),"fails_again%":round(100*r,1),"times":round(r/b,1)}
for e in E: out["library"][f"share of {e} failures that also fail in the library index"]=round(100*float((F[e][0]&W["nq"][0]).sum()/F[e][0].sum()),1)
print(json.dumps(out,indent=1)); json.dump(out,open(f"{B}/results/phaseS/repeat.json","w"),indent=1)
