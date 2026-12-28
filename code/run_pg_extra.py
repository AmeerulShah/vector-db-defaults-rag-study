"""Further pgvector runs (default index and search settings, bge-small). Usage: run_pg_extra.py rand300k|pages300k|shuffled
rand300k / pages300k: a sample of 300,000 passages (single passages at random / whole Wikipedia pages at random); truth recomputed inside the sample.
shuffled: the full collection inserted in random order; also 1,000+ questions from other fields that the collection was not made for."""
import json, os, sys, time
import numpy as np
from engines import ENGINES
v=sys.argv[1]; B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseV"; fn=f"{O}/x_pgvector__{v}.npz"
if os.path.exists(fn): print("exists",fn); sys.exit()
C=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); N,d=C.shape
class Rows:                      # hands the passages to the loader in the wanted order without copying the whole collection
    def __init__(s,ix): s.ix=ix; s.shape=(len(ix),d)
    def __len__(s): return len(s.ix)
    def __iter__(s):
        for a in range(0,len(s.ix),50000):
            j=s.ix[a:a+50000]; o=np.argsort(j); b=np.asarray(C[j[o]]); r=np.empty_like(o); r[o]=np.arange(len(o)); yield from b[r]
QS={n:np.load(f"{B}/data/qsets/{n}__bge-small.npy") for n in ("nq","triviaqa","popqa")}
if v=="shuffled": ix=np.random.default_rng(88).permutation(N); QS["oos"]=np.concatenate([np.load(f"{B}/data/{s}/queries.npy") for s in ("fiqa","scifact","nfcorpus","trec-covid")])
elif v=="rand300k": ix=np.sort(np.random.default_rng(0).choice(N,300_000,replace=False)); QS={"nq":QS["nq"]}
elif v=="pages300k":
    pg=np.load(f"{B}/data/nq/page_codes.npy"); K=pg.max()+1; cnt=np.bincount(pg,minlength=K); o=np.random.default_rng(300).permutation(K); take=o[:np.searchsorted(np.cumsum(cnt[o]),300_000)+1]; m=np.zeros(K,bool); m[take]=True; ix=np.where(m[pg])[0]; QS={"nq":QS["nq"]}
R=Rows(ix); it=iter(R); assert np.allclose(next(it),C[ix[0]]) and np.allclose(next(it),C[ix[1]])
e=ENGINES["pgvector"](); t=time.time(); e.load(list(range(len(ix))),R,build=None); print(v,"load",round(time.time()-t),"s",len(ix),flush=True); out={}
def one(q,ef,k=10):
    if ef: e.conn.execute(f"SET hnsw.ef_search = {ef}")
    r=e.conn.execute("SELECT id, 1-(embedding <=> %s) FROM bench ORDER BY embedding <=> %s LIMIT %s",(q,q,k)).fetchall()
    if ef: e.conn.execute("RESET hnsw.ef_search")
    return [x[0] for x in r],[float(x[1]) for x in r]
if v!="shuffled":
    S=[]; X=np.asarray(C[ix],np.float32); T=np.argsort(-(QS["nq"]@X.T),axis=1)[:,:10] if len(ix)<50000 else np.concatenate([(lambda s:np.take_along_axis(p:=np.argpartition(-s,10,axis=1)[:,:10],np.argsort(-np.take_along_axis(s,p,1),axis=1),1))(QS["nq"][a:a+200]@X.T) for a in range(0,len(QS["nq"]),200)]); out["nq_truth"]=ix[T].astype(np.int32); del X
for qn,Q in QS.items():
    for m,ef in (("D",None),("U512",512)):
        I=np.full((len(Q),10),-1,np.int64); S=np.full((len(Q),10),-9,np.float32)
        for j,q in enumerate(Q): a,s=one(q,ef); I[j,:len(a)]=a; S[j,:len(s)]=s
        out[f"{qn}_{m}_I"]=np.where(I>=0,ix[np.maximum(I,0)],-1).astype(np.int32); out[f"{qn}_{m}_S"]=S; print(v,qn,m,"done",flush=True)
np.savez_compressed(fn,**out); E=np.load(f"{B}/results/phaseT/exact_bge-small.npz")
for qn in QS:
    if qn=="oos": continue
    T=out["nq_truth"] if "nq_truth" in out else E[f"{qn}_I"][:,:10]; h=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(out[f"{qn}_D_I"],T)]); print(v,qn,"recall",round(float(h.mean()/10),4),"complete misses",int((h==0).sum()),"%.2f%%"%(100*(h==0).mean()),"failures %.2f%%"%(100*(h<=5).mean()),flush=True)
print("PGX_DONE",v,flush=True)
