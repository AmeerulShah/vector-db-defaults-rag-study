"""Phase T4: causal test. Rebuild the default-like index, find the failing queries at ef 40, then add ONE link for each of them (from the best passage the search
returned to the true best passage) and search again with the same effort. If a missing door is the cause, the failures disappear while everything else stays the same.
Control: add the same number of links to random passages instead."""
import json, os, sys, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; faiss.omp_set_num_threads(int(os.environ.get("NT","8")))
tag=sys.argv[1] if len(sys.argv)>1 else "bge-small"; M,EFC,EF=16,64,40
C=np.load(f"{B}/data/nq/corpus.npy" if tag=="bge-small" else f"{B}/data/nq__{tag}/corpus.npy",mmap_mode="r"); N,d=C.shape; X=np.load(f"{O}/exact_{tag}.npz")
h=faiss.IndexHNSWFlat(d,M,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=EFC; h.hnsw.rng=faiss.RandomGenerator(1000); t=time.time(); h.add(np.ascontiguousarray(C)); print("built",round(time.time()-t),"s",flush=True)
off=faiss.vector_to_array(h.hnsw.offsets).astype(np.int64); nb0=faiss.vector_to_array(h.hnsw.neighbors).copy(); m0=2*M; h.hnsw.efSearch=EF; out={}
rng=np.random.default_rng(0)
for qn in ("nq","triviaqa","popqa"):
    Q=np.load(f"{B}/data/qsets/{qn}__{tag}.npy"); T=X[f"{qn}_I"][:,:10]; rc=lambda I:np.array([len(set(a)&set(b))/10 for a,b in zip(I,T)])
    faiss.copy_array_to_vector(nb0,h.hnsw.neighbors); S,I=h.search(Q,10); r0=rc(I); bad=np.where(r0<=.5)[0]; res={"n":len(Q),"recall_before":round(float(r0.mean()),4),"fail_before":int(len(bad)),"zero_before":int((r0==0).sum())}
    for mode in ("true","random"):
        nb=nb0.copy(); last={}
        for q in bad:
            u=int(I[q][0]); v=int(T[q][0]) if mode=="true" else int(rng.integers(N)); s=off[u]; row=nb[s:s+m0]; k=np.where(row<0)[0]; j=int(k[0]) if len(k) else m0-1-last.get(u,0)%8; last[u]=last.get(u,0)+1
            if v not in row: nb[s+j]=v
        faiss.copy_array_to_vector(nb,h.hnsw.neighbors); _,I2=h.search(Q,10); r=rc(I2); res[f"after_one_{mode}_link"]={"recall":round(float(r.mean()),4),"fail_left_among_failed":int((r[bad]<=.5).sum()),"fail_total":int((r<=.5).sum()),"zero_total":int((r==0).sum()),"mean_recall_of_failed_before_after":[round(float(r0[bad].mean()),3),round(float(r[bad].mean()),3)]}
    out[qn]=res; print(qn,json.dumps(res),flush=True)
json.dump(out,open(f"{O}/door_test_{tag}.json","w"),indent=1); print("DOOR_DONE",flush=True)
