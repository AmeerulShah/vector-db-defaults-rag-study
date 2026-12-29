"""Can a sample warn of complete misses in the full collection? White-box index (Faiss HNSW, M=16, ef_c=64, ef=40), the same random samples as phase_t_growth2.py: for every search the number m of closest passages that are all missing from the result (m = rank of the best returned passage minus one, at most 10). -> results/phaseT/growth_rule.json"""
import json, os, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; faiss.omp_set_num_threads(int(os.environ.get("NT","5"))); C=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/nq/queries.npy"); fn=f"{T}/growth_rule.json"; out=json.load(open(fn)) if os.path.exists(fn) else {}
def ahead(I,E): return [next((r for r,x in enumerate(b) if x in s),10) for b,s in zip(E.tolist(),(set(a) for a in I.tolist()))]
for n in (10_000,30_000,100_000,300_000,1_000_000):
    for seed in (0,1,2):
        k=f"{n}|{seed}"
        if k in out: continue
        t=time.time(); ix=np.sort(np.random.default_rng(seed).choice(N,n,replace=False)); X=np.asarray(C[ix],dtype=np.float32); fl=faiss.IndexFlatIP(X.shape[1]); fl.add(X); _,E=fl.search(Q,10); del fl
        h=faiss.IndexHNSWFlat(X.shape[1],16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=64; h.add(X); h.hnsw.efSearch=40; _,I=h.search(Q,10); a=np.array(ahead(I,E)); out[k]=[100*float((a>=m).mean()) for m in range(1,11)]; json.dump(out,open(fn,"w"),indent=1); print(k,round(time.time()-t),"s",[round(x,2) for x in out[k]],flush=True); del h,X
print("GROWTH_RULE_DONE",flush=True)
