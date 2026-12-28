"""Size of the pockets in samples of the collection: how long must the list be to reach the closest passage? The same walk as in phase_t_closest.py (links of a white-box index: Faiss HNSW, M=16, ef_c=64), for random samples of 300,000 passages (three draws), with exact results recomputed for every sample. -> results/phaseT/pocket_samples.json
Usage: phase_t_pocket300k.py [size]"""
import heapq, json, os, sys, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; faiss.omp_set_num_threads(int(os.environ.get("NT","6"))); C=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/nq/queries.npy"); size=int(sys.argv[1]) if len(sys.argv)>1 else 300_000; fn=f"{T}/pocket_samples.json"; out=json.load(open(fn)) if os.path.exists(fn) else {}; L=3000; INF=10**6
for seed in (0,1,2):
    k=f"{size}|{seed}"
    if k in out: continue
    t=time.time(); X=np.asarray(C[np.sort(np.random.default_rng(seed).choice(N,size,replace=False))],dtype=np.float32); fl=faiss.IndexFlatIP(X.shape[1]); fl.add(X); _,TI=fl.search(Q,L); del fl
    h=faiss.IndexHNSWFlat(X.shape[1],16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=64; h.add(X); h.hnsw.efSearch=40; _,I=h.search(Q,10); h.hnsw.efSearch=10; _,I0=h.search(Q,10); G=faiss.vector_to_array(h.hnsw.neighbors); O=faiss.vector_to_array(h.hnsw.offsets).astype(np.int64); g=[G[O[i]:O[i]+32] for i in range(size)]; del h; rank=np.full(size,99999,np.int32); n=len(Q); PC=np.full(n,INF); full=0
    for q in range(n):
        ids=TI[q]; rank[ids]=np.arange(1,L+1); s=[int(rank[i]) for i in I0[q] if i>=0 and rank[i]<=L]; seen=set(s); hp=list(s); heapq.heapify(hp); pops=worst=pos=0
        while hp:
            r=heapq.heappop(hp); pops+=1
            if r>worst: worst=r; pos=pops
            if r==1: PC[q]=pos; break
            for u in g[ids[r-1]].tolist():
                if u>=0:
                    y=int(rank[u])
                    if y<=L and y not in seen: seen.add(y); heapq.heappush(hp,y)
        rank[ids]=99999
        if PC[q]==INF:
            full+=1; aim=int(ids[0]); st=[int(i) for i in I0[q] if i>=0]; seen=set(st); hp=[(-float(X[i]@Q[q]),i) for i in st]; heapq.heapify(hp); pops=pos=0; low=9.
            while hp and pops<5000:
                a,i=heapq.heappop(hp); pops+=1
                if -a<low: low=-a; pos=pops
                if i==aim: PC[q]=pos; break
                nb=[int(u) for u in g[i] if u>=0 and int(u) not in seen]
                if nb: seen.update(nb); [heapq.heappush(hp,(-float(v),u)) for v,u in zip(X[np.array(nb)]@Q[q],nb)]
    E=TI[:,:10]; miss=~(I==E[:,:1]).any(1); hit=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,E)]); med=lambda x:[float(v) for v in np.percentile(x,[25,50,75])]
    out[k]={"blind spots %":100*float(miss.mean()),"complete misses %":100*float((hit==0).mean()),"list needed, blind spots: quartiles":med(PC[miss]),"list needed, other questions: quartiles":med(PC[~miss]),"needed > 40 %":100*float((PC>40).mean()),"agreement %":100*float(((PC>40)==miss).mean()),"passages lost per blind spot":float(10-hit[miss].mean()),"needed, blind spots without a path":int((PC[miss]==INF).sum()),"walks over the whole graph":full,"s":round(time.time()-t)}; json.dump(out,open(fn,"w"),indent=1); print(k,json.dumps(out[k]),flush=True); del X,g
print("POCKET_SAMPLES_DONE")
