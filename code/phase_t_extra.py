"""Further white-box runs. Usage: phase_t_extra.py shuffle | pages
shuffle: same data, passages inserted in random order (one build). Do the same questions still fail? Also searches questions from other fields (FiQA, SciFact, NFCorpus, TREC-COVID) that the collection was not made for.
pages:   growth of the collection when whole Wikipedia pages are sampled instead of single passages; truth recomputed in every sample; three draws."""
import json, os, sys, time
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; faiss.omp_set_num_threads(int(os.environ.get("NT","8"))); C=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); N,d=C.shape
QS={n:np.load(f"{B}/data/qsets/{n}__bge-small.npy") for n in ("nq","triviaqa","popqa")}; hits=lambda I,T:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,T)])
if sys.argv[1]=="shuffle":
    fn=f"{O}/run_shuffled_M16_efc64_b0.npz"
    if os.path.exists(fn): print("exists"); sys.exit()
    QS["oos"]=np.concatenate([np.load(f"{B}/data/{s}/queries.npy") for s in ("fiqa","scifact","nfcorpus","trec-covid")]); p=np.random.default_rng(77).permutation(N); h=faiss.IndexHNSWFlat(d,16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=64; h.hnsw.rng=faiss.RandomGenerator(5000); t=time.time()
    X=np.empty((N,d),np.float32)
    for s in range(0,N,200000):
        o=np.argsort(p[s:s+200000]); b=np.asarray(C[np.sort(p[s:s+200000])]); inv=np.empty(len(o),np.int64); inv[o]=np.arange(len(o)); X[s:s+200000]=b[inv]
    print("permuted",round(time.time()-t),"s",flush=True); assert np.allclose(X[12345],C[p[12345]]); h.add(X); del X; print("built",round(time.time()-t),"s",flush=True); out={}
    for q,Q in QS.items():
        for ef in (40,64,100,128,256,512): h.hnsw.efSearch=ef; S,I=h.search(Q,10); out[f"{q}_ef{ef}_I"]=np.where(I>=0,p[np.maximum(I,0)],-1).astype(np.int32); out[f"{q}_ef{ef}_S"]=S
    np.savez_compressed(fn,**out); X_=np.load(f"{O}/exact_bge-small.npz"); [print(q,"recall",hits(out[f"{q}_ef40_I"],X_[f"{q}_I"][:,:10]).mean()/10,"complete misses",(hits(out[f"{q}_ef40_I"],X_[f"{q}_I"][:,:10])==0).sum()) for q in ("nq","triviaqa","popqa")]; print("SHUFFLE_DONE",flush=True)
else:
    pf=f"{B}/data/nq/page_codes.npy"
    if not os.path.exists(pf):
        from datasets import load_dataset
        c=load_dataset("BeIR/nq","corpus",split="corpus"); np.save(pf,c.data.column("title").to_pandas().astype("category").cat.codes.to_numpy().astype(np.int32))
    pg=np.load(pf); K=pg.max()+1; cnt=np.bincount(pg,minlength=K); fn=f"{O}/growth_pages.json"; out=json.load(open(fn)) if os.path.exists(fn) else {"pages":int(K),"passages per page (mean, median)":[float(cnt.mean()),float(np.median(cnt))]}; Q=QS["nq"]
    for n in (100_000,300_000,1_000_000):
        for seed in (0,1,2):
            key=f"{n}|{seed}"
            if key in out: continue
            o=np.random.default_rng(300+seed).permutation(K); take=o[:np.searchsorted(np.cumsum(cnt[o]),n)+1]; m=np.zeros(K,bool); m[take]=True; ix=np.where(m[pg])[0]; X=np.asarray(C[ix],np.float32); f=faiss.IndexFlatIP(d); f.add(X); _,T=f.search(Q,10); del f
            h=faiss.IndexHNSWFlat(d,16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=64; h.hnsw.rng=faiss.RandomGenerator(4000+seed); h.add(X); del X; r={"n":len(ix)}
            for ef in (40,100): h.hnsw.efSearch=ef; _,I=h.search(Q,10); k=hits(I,T); r[str(ef)]={"recall":float(k.mean()/10),"zero%":100*float((k==0).mean()),"fail%":100*float((k<=5).mean())}
            out[key]=r; json.dump(out,open(fn,"w"),indent=1); print(key,r,flush=True); del h
    print("PAGES_DONE",flush=True)
