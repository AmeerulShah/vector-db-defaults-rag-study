"""Phase S6: which outside signal best flags a failed search? All computed from what the engine returns (scores, ids), plus a small fixed sample of the collection."""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseS"; P=np.load(f"{O}/per_query.npz"); X=np.load(f"{O}/exact_top200.npz"); ei,es=X["idx"][:,:10],X["sim"]; n=len(ei)
Q=np.load(f"{B}/data/nq/queries.npy"); C=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); N=len(C)
ix=np.sort(np.random.default_rng(0).choice(N,20000,replace=False)); Sm=Q@np.asarray(C[ix]).T; mu,sd=Sm.mean(1),Sm.std(1); smax=np.sort(Sm,1)[:,-10:].mean(1); zmax=mu+sd*np.sqrt(2*np.log(N))
def auc(s,y):
    from scipy.stats import rankdata
    r=rankdata(s); a=y.sum(); return round(float((r[y].sum()-a*(a+1)/2)/(a*(len(y)-a))),3) if 0<a<len(y) else None
rec=lambda nm:np.array([len(set(P[f"idx__{nm}"][q])&set(ei[q]))/10 for q in range(n)])
def coh(I):   # mean pairwise similarity of the returned passages
    u=np.unique(I[I>=0]); V=np.asarray(C[u]); W=V[np.searchsorted(u,np.where(I<0,u[0],I))]; G=np.einsum("qid,qjd->qij",W,W); return (G.sum((1,2))-10)/90
out={}
for e in ("qdrant","weaviate","chroma","pgvector","milvus"):
    nm=f"{e}__dflt-efdef"; r=rec(nm); f=r<=.5; z=r==0; S=np.sort(P[f"sims__{nm}"],1)[:,::-1]; t1=S[:,0]; sig={"best score":-t1,"mean of 10 scores":-S.mean(1),"10th score":-S[:,9],"spread best-10th":-(t1-S[:,9]),"standard deviation":-S.std(1),
        "best score minus sample mean":-(t1-mu),"best score in sample SDs":-(t1-mu)/sd,"best score minus sample top-10":-(t1-smax),"shortfall vs extrapolated maximum":zmax-t1,"coherence of returned passages":-coh(P[f"idx__{nm}"])}
    alt=f"{e}__dflt-ef64" if e!="chroma" else "chroma__dflt-ef128"; I2=P[f"idx__{alt}"]; sig["disagreement with a second search (other effort)"]=np.array([10-len(set(a)&set(b)) for a,b in zip(P[f"idx__{nm}"],I2)])
    out[e]={k:[auc(v,f),auc(v,z)] for k,v in sig.items()}
print(f"{'signal':52s}"+"".join(f"{e:>18s}" for e in out)); 
for k in out["pgvector"]: print(f"{k:52s}"+"".join(f"{str(out[e][k]):>18s}" for e in out))
json.dump(out,open(f"{O}/signalcmp.json","w"),indent=1)
