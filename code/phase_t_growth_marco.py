"""Growth of the second collection (MS MARCO) in the white-box index (Faiss HNSW, M=16, ef_c=64, ef=40), as phase_t_growth2.py does for the first: closest passage lost and all ten lost in random samples; exact results are recomputed for every sample; three draws per size. The full collection is in run_marco_M16_efc64_b*.npz. No build starts while a load test runs. -> results/phaseT/growth_marco.json"""
import json, os, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; faiss.omp_set_num_threads(int(os.environ.get("NT","4"))); C=np.load(f"{B}/data/marco/corpus.npy",mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/qsets/marco__marco.npy").astype(np.float32); fn=f"{T}/growth_marco.json"; out=json.load(open(fn)) if os.path.exists(fn) else {}
for n in (300_000,100_000,1_000_000):
    for seed in (0,1,2):
        k=f"{n}|{seed}"
        if k in out: continue
        while os.path.exists("/tmp/timing_now"): time.sleep(20)
        t=time.time(); ix=np.sort(np.random.default_rng(seed).choice(N,n,replace=False)); X=np.asarray(C[ix],dtype=np.float32); fl=faiss.IndexFlatIP(X.shape[1]); fl.add(X); _,E=fl.search(Q,10); del fl
        h=faiss.IndexHNSWFlat(X.shape[1],16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=64
        for a in range(0,n,25_000): 
            while os.path.exists("/tmp/timing_now"): time.sleep(20)
            h.add(X[a:a+25_000])
        h.hnsw.efSearch=40; _,I=h.search(Q,10); hit=np.array([len(set(a)&set(b)) for a,b in zip(I.tolist(),E.tolist())]); lost=np.array([b[0] not in a for a,b in zip(I.tolist(),E.tolist())]); out[k]={"closest lost %":100*float(lost.mean()),"complete miss %":100*float((hit==0).mean()),"recall":float(hit.mean()/10),"s":round(time.time()-t,1)}; json.dump(out,open(fn,"w"),indent=1); print(k,out[k],flush=True); del h,X
print("GROWTH_MARCO_DONE")
