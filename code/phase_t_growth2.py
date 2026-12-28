"""Growth of the collection in the white-box index (Faiss HNSW, M=16, ef_c=64, ef=40): how often the closest passage is lost and how often all ten, in random samples of single passages; exact results are recomputed for every sample. Three draws per size, one saved step per draw. -> results/phaseT/growth2.json"""
import json, os, sys, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; faiss.omp_set_num_threads(int(os.environ.get("NT","8"))); C=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/nq/queries.npy"); fn=f"{T}/growth2.json"; out=json.load(open(fn)) if os.path.exists(fn) else {}
for n in (10_000,30_000,100_000,300_000,1_000_000):
    for seed in (0,1,2):
        k=f"{n}|{seed}"
        if k in out: continue
        t=time.time(); ix=np.sort(np.random.default_rng(seed).choice(N,n,replace=False)); X=np.asarray(C[ix],dtype=np.float32); fl=faiss.IndexFlatIP(X.shape[1]); fl.add(X); _,E=fl.search(Q,10); del fl
        h=faiss.IndexHNSWFlat(X.shape[1],16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=64; h.add(X); h.hnsw.efSearch=40; _,I=h.search(Q,10); hit=np.array([len(set(a)&set(b)) for a,b in zip(I.tolist(),E.tolist())]); lost=np.array([b[0] not in a for a,b in zip(I.tolist(),E.tolist())]); out[k]={"closest lost %":100*float(lost.mean()),"complete miss %":100*float((hit==0).mean()),"recall":float(hit.mean()/10),"s":round(time.time()-t,1)}; json.dump(out,open(fn,"w"),indent=1); print(k,out[k],flush=True); del h,X
print("GROWTH2_DONE")
