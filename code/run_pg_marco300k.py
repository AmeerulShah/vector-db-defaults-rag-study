"""Samples of 300,000 single passages of the second collection (MS MARCO) in pgvector with default index and search settings; exact results recomputed inside the sample; two draws. Usage: run_pg_marco300k.py <seed> -> results/phaseV/x_pgvector__marco300k_s<seed>.npz"""
import os, sys, time
import numpy as np
from engines import ENGINES
sd=int(sys.argv[1]); B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); fn=f"{B}/results/phaseV/x_pgvector__marco300k_s{sd}.npz"
if os.path.exists(fn): print("exists",fn); sys.exit()
C=np.load(f"{B}/data/marco/corpus.npy",mmap_mode="r"); Q=np.load(f"{B}/data/qsets/marco__marco.npy"); ix=np.sort(np.random.default_rng(sd).choice(len(C),300_000,replace=False)); X=np.asarray(C[ix],np.float32)
top=lambda s:np.take_along_axis(p:=np.argpartition(-s,10,axis=1)[:,:10],np.argsort(-np.take_along_axis(s,p,1),axis=1),1)
T=np.concatenate([top(Q[a:a+200]@X.T) for a in range(0,len(Q),200)]); e=ENGINES["pgvector"](); t=time.time(); e.load(list(range(len(ix))),X,build=None); print("load",round(time.time()-t),"s",flush=True); out={"marco_truth":ix[T].astype(np.int32)}
for m,ef in (("D",None),("U512",512)):
    if ef: e.conn.execute(f"SET hnsw.ef_search = {ef}")
    I=np.full((len(Q),10),-1,np.int64); S=np.full((len(Q),10),-9,np.float32)
    for j,q in enumerate(Q): r=e.conn.execute("SELECT id, 1-(embedding <=> %s) FROM bench ORDER BY embedding <=> %s LIMIT 10",(q,q)).fetchall(); I[j,:len(r)]=[x[0] for x in r]; S[j,:len(r)]=[x[1] for x in r]
    out[f"marco_{m}_I"]=np.where(I>=0,ix[np.maximum(I,0)],-1).astype(np.int32); out[f"marco_{m}_S"]=S
np.savez_compressed(fn,**out); h=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(out["marco_D_I"],out["marco_truth"])]); l=np.array([b[0] not in a for a,b in zip(out["marco_D_I"].tolist(),out["marco_truth"].tolist())]); print("marco300k seed",sd,"recall %.3f blind spots %.2f%% complete misses %.2f%%"%(h.mean()/10,100*l.mean(),100*(h==0).mean())); print("MARCO300K_DONE",sd,flush=True)
