"""Phase T1: how does the share of failing queries change with collection size? FAISS HNSW with the two default parameter sets the engines ship
(pgvector-like M16/efC64/ef40 and Qdrant/Chroma-like M16/efC100/ef100), nested random subsets of NQ, truth recomputed per subset."""
import json, os, time, sys
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; os.makedirs(O,exist_ok=True)
faiss.omp_set_num_threads(int(os.environ.get("NT","8")))
tag=sys.argv[1] if len(sys.argv)>1 else "bge-small"; cf=f"{B}/data/nq/corpus.npy" if tag=="bge-small" else f"{B}/data/nq__{tag}/corpus.npy"
C=np.load(cf,mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/qsets/nq__{tag}.npy") if tag!="bge-small" else np.load(f"{B}/data/nq/queries.npy")
fn=f"{O}/scale_{tag}.json"; out=json.load(open(fn)) if os.path.exists(fn) else {}
SIZES=[10_000,30_000,100_000,300_000,1_000_000]
for n in SIZES:
    for seed in (0,1,2):
        need=[k for k in (f"{n}|{seed}|{m}|{c}" for m,c in ((16,64),(16,100))) if k not in out]
        if not need: continue
        ix=np.sort(np.random.default_rng(seed).choice(N,n,replace=False)); X=np.asarray(C[ix],dtype=np.float32)
        fl=faiss.IndexFlatIP(X.shape[1]); fl.add(X); _,T=fl.search(Q,10); del fl
        for m,c in ((16,64),(16,100)):
            key=f"{n}|{seed}|{m}|{c}"
            if key in out: continue
            t=time.time(); h=faiss.IndexHNSWFlat(X.shape[1],m,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=c; h.add(X); bt=time.time()-t; r={}
            for ef in (40,100,512):
                h.hnsw.efSearch=ef; faiss.cvar.hnsw_stats.reset(); S,I=h.search(Q,10); rc=np.array([len(set(a)&set(b))/10 for a,b in zip(I,T)])
                r[ef]={"recall":round(float(rc.mean()),4),"zero%":round(100*float((rc==0).mean()),3),"le50%":round(100*float((rc<=.5).mean()),3),"ndis_per_q":int(faiss.cvar.hnsw_stats.ndis/len(Q))}
            out[key]={"build_s":round(bt,1),"by_ef":r}; json.dump(out,open(fn,"w"),indent=1); print(key,round(bt,1),"s",r,flush=True); del h
print("SCALE_DONE",flush=True)
