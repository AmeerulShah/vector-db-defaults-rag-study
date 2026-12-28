"""Phase S1 (2026-12-26): geometry of the queries that fail, and cheap signs that a returned list is wrong.
Uses only stored runs + stored vectors (no engine runs). Outputs results/phaseS/{exact_top200.npz, per_query.npz, signals.json}."""
import json, os, glob, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); R=f"{B}/results/nq/"; O=f"{B}/results/phaseS"; os.makedirs(O,exist_ok=True)
D=f"{B}/data/nq/"
Q=np.load(D+"queries.npy").astype(np.float32); C=np.load(D+"corpus.npy",mmap_mode="r"); qid=[str(x) for x in json.load(open(D+"query_ids.json"))]; cid=[str(x) for x in json.load(open(D+"corpus_ids.json"))]
row={c:i for i,c in enumerate(cid)}; print(Q.shape,C.shape,flush=True)
runs={}
for f in sorted(glob.glob(R+"*__k10.json")):
    n=os.path.basename(f)[:-10]; d=json.load(open(f))["results"]
    runs[n]=np.array([[row[str(x)] for x in d[q][:10]]+[-1]*(10-len(d[q][:10])) for q in qid],dtype=np.int64)
names=sorted(runs); print(len(names),"runs",flush=True)
# similarity of every returned doc
sims={}
for n in names:
    I=runs[n]; u=np.unique(I[I>=0]); V=np.asarray(C[u]); pos=np.searchsorted(u,np.where(I<0,u[0],I)); sims[n]=np.einsum("ijk,ik->ij",V[pos],Q).astype(np.float32); sims[n][I<0]=-9
top1=np.stack([sims[n].max(1) for n in names],1)   # q x runs
# full exact pass: top-200 and, for each run, how many passages in the corpus beat its best returned passage
K=200; N=C.shape[0]; bs=np.full((len(Q),K),-9,np.float32); bi=np.full((len(Q),K),-1,np.int64); cnt=np.zeros_like(top1,dtype=np.int64); t=time.time()
for s in range(0,N,60000):
    X=np.asarray(C[s:s+60000],dtype=np.float32); S=Q@X.T
    for j in range(len(names)): cnt[:,j]+=(S>top1[:,[j]]+1e-6).sum(1)
    p=np.argpartition(-S,K-1,axis=1)[:,:K]; ps=np.take_along_axis(S,p,1)
    ms=np.concatenate([bs,ps],1); mi=np.concatenate([bi,p+s],1); o=np.argsort(-ms,axis=1)[:,:K]; bs=np.take_along_axis(ms,o,1); bi=np.take_along_axis(mi,o,1)
    if s%600000==0: print(s,round(time.time()-t),"s",flush=True)
np.savez_compressed(f"{O}/exact_top200.npz",sim=bs,idx=bi); np.savez_compressed(f"{O}/per_query.npz",names=np.array(names),beaten=cnt,top1=top1,**{f"sims__{n}":sims[n] for n in names},**{f"idx__{n}":runs[n] for n in names})
print("saved",round(time.time()-t),"s",flush=True)
