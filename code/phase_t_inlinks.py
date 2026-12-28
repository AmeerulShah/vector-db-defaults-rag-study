"""Are the right passages of a complete miss an island in the index? For the exact top-10 of each question: share of their incoming links that come from the same Wikipedia page, and how many links come from other pages.
White-box graph M16/efC64 build 0, search effort 40. -> results/phaseT/inlinks.json"""
import json, os
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
from datasets import load_dataset
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; c=load_dataset("BeIR/nq","corpus",split="corpus"); t=c.data.column("title").to_pandas(); page=t.astype("category").cat.codes.to_numpy().astype(np.int32) if hasattr(t,"astype") else None
g=np.load(f"{T}/graph_bge-small_M16_efc64_b0.npy",mmap_mode="r"); N=len(g); X=np.load(f"{T}/exact_bge-small.npz"); R=np.load(f"{T}/run_bge-small_M16_efc64_b0.npz"); out={}
need=np.zeros(N,bool)
for q in ("nq","triviaqa","popqa"): need[np.unique(X[f"{q}_I"][:,:10])]=True
src=[]; dst=[]
for s in range(0,N,200000):
    G=np.asarray(g[s:s+200000]); r,cc=np.nonzero((G>=0)&need[np.maximum(G,0)]); src.append(r+s); dst.append(G[r,cc])
src=np.concatenate(src); dst=np.concatenate(dst); o=np.argsort(dst,kind="stable"); src,dst=src[o],dst[o]; st=np.searchsorted(dst,np.arange(N)); en=np.searchsorted(dst,np.arange(N),side="right")
for q in ("nq","triviaqa","popqa"):
    E=X[f"{q}_I"][:,:10]; h=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(R[f"{q}_ef40_I"],E)]); same=np.zeros(len(E)); outside=np.zeros(len(E)); within=np.zeros(len(E)); tot=np.zeros(len(E)); major=np.zeros(len(E))
    for j,r in enumerate(E):
        S=np.concatenate([src[st[i]:en[i]] for i in r]); D=np.concatenate([np.full(en[i]-st[i],i) for i in r]); tot[j]=len(S); sp=page[S]==page[D]; same[j]=sp.mean() if len(S) else np.nan; outside[j]=(~sp).sum(); within[j]=np.isin(S,r).mean() if len(S) else np.nan; major[j]=np.unique(page[r],return_counts=True)[1].max()/10
    out[q]={k:{"n":int(m.sum()),"in-links per right passage":round(float(tot[m].mean()/10),1),"same-page share of in-links %":round(100*float(np.nanmean(same[m])),1),"in-links from other pages, all ten passages (median)":float(np.median(outside[m])),"share of in-links from within the ten %":round(100*float(np.nanmean(within[m])),1),"right passages from one page (mean of 10)":round(10*float(major[m].mean()),1)} for k,m in (("complete miss",h==0),("partial 1-5",(h>0)&(h<=5)),("near 6-9",(h>5)&(h<10)),("perfect",h==10),("all others",h>0))}
json.dump(out,open(f"{T}/inlinks.json","w"),indent=1); print(json.dumps(out,indent=1))
