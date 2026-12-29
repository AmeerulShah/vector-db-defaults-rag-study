"""One default build with the passages in random order (the same order as run_pg_extra.py shuffled), then the default search for every question. Do the same questions fail when the loading order changes? Usage: load_only_shuffled.py <qdrant|weaviate|chroma|milvus> [limit_docs] -> results/phaseV/x_<engine>__shuffled.npz"""
import os, sys, time
import numpy as np
from engines import ENGINES
from vclient import Client
eng=sys.argv[1]; LIM=int(sys.argv[2]) if len(sys.argv)>2 else 0; B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); fn=f"{B}/results/phaseV/x_{eng}__shuffled{'_pilot' if LIM else ''}.npz"
if os.path.exists(fn): print("exists",fn); sys.exit()
C=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); N,d=C.shape; ix=np.random.default_rng(88).permutation(N); ix=ix[:LIM] if LIM else ix
class Rows:                      # hands the passages to the loader in the random order, block by block
    def __init__(s): s.shape=(len(ix),d); s.a=-1; s.dtype=C.dtype
    def __len__(s): return len(ix)
    def block(s,a):
        if a!=s.a: j=ix[a:a+50000]; o=np.argsort(j); b=np.asarray(C[j[o]]); s.b=np.empty_like(b); s.b[o]=b; s.a=a
        return s.b
    def __getitem__(s,k):
        if isinstance(k,slice):
            a,b,_=k.indices(len(ix)); p=[]
            while a<b: q=a//50000*50000; e=min(b,q+50000); p.append(s.block(q)[a-q:e-q]); a=e
            return np.concatenate(p) if p else np.empty((0,d),C.dtype)
        k=int(k); q=k//50000*50000; return s.block(q)[k-q]
    def __iter__(s):
        for a in range(0,len(ix),50000): yield from s.block(a)
R=Rows(); assert np.allclose(R[0],C[ix[0]]) and np.allclose(R[len(ix)-1],C[ix[-1]]) and np.allclose(R[49998:50003] if len(ix)>50003 else R[5:9],C[ix[49998:50003]] if len(ix)>50003 else C[ix[5:9]])
e=ENGINES[eng](); t=time.time(); e.load(list(range(len(ix))),R,build=None); print(eng,"shuffled load",round(time.time()-t),"s",len(ix),flush=True); c=Client(eng); out={}
for q in ("nq","triviaqa","popqa"):
    Q=np.load(f"{B}/data/qsets/{q}__bge-small.npy"); Q=Q[:200] if LIM else Q; I=np.full((len(Q),10),-1,np.int64); S=np.zeros(len(Q),np.float32)
    for j,x in enumerate(Q): a,s=c.one(x); I[j,:len(a)]=a; S[j]=s
    out[f"{q}_D_I"]=np.where(I>=0,ix[np.maximum(I,0)],-1).astype(np.int32); out[f"{q}_D_S"]=S
    if not LIM: X=np.load(f"{B}/results/phaseT/exact_bge-small.npz")[f"{q}_I"][:,:10]; print(eng,q,"recall",round(float(np.mean([len(set(a.tolist())&set(b.tolist()))/10 for a,b in zip(out[f'{q}_D_I'],X)])),4),"blind %.2f%%"%(100*np.mean([int(b[0]) not in set(a.tolist()) for a,b in zip(out[f'{q}_D_I'],X)])),flush=True)
    else: w=np.asarray(C[np.sort(ix)],np.float32)@Q.T; print(eng,q,"pilot: best score equals exact in",round(float(np.mean(np.abs(w.max(0)-S)<1e-3)),3),flush=True)
np.savez_compressed(fn,**out); print("SHUFFLED_DONE",eng,flush=True); c.close(); os._exit(0)
