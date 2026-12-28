"""Phase T: grow only the haystack. The right passages (exact top-10 of the full collection) and, in design 'near100', the whole neighbourhood of every question (exact top-100) are present at every size;
the rest is a random draw. So the truth never changes and the only thing that grows is the number of other passages. pgvector's default parameters (M16, efC64), search effort 40 and 100.
Usage: phase_t_haystack.py <emb_tag> <qset> -> results/phaseT/haystack_<emb>_<qset>.json"""
import json, os, sys, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; tag=sys.argv[1]; qn=sys.argv[2]; faiss.omp_set_num_threads(int(os.environ.get("NT","8")))
C=np.load(f"{B}/data/nq/corpus.npy" if tag=="bge-small" else f"{B}/data/nq__{tag}/corpus.npy",mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/qsets/{qn}__{tag}.npy"); T=np.load(f"{O}/exact_{tag}.npz")[f"{qn}_I"]
fn=f"{O}/haystack_{tag}_{qn}.json"; out=json.load(open(fn)) if os.path.exists(fn) else {}
PLAN=[("top10",10,(50_000,100_000,300_000,1_000_000)),("near100",100,(300_000,600_000,1_000_000,1_600_000))]
for seed in (0,1,2):
    for nm,k,sizes in PLAN:
        must=np.unique(T[:,:k]); rest=np.setdiff1d(np.arange(N),must); perm=np.random.default_rng(100+seed).permutation(rest)
        for n in sizes:
            key=f"{nm}|{n}|{seed}"
            if key in out or n<len(must): continue
            ix=np.sort(np.concatenate([must,perm[:n-len(must)]])); X=np.asarray(C[ix],np.float32); h=faiss.IndexHNSWFlat(X.shape[1],16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=64; h.hnsw.rng=faiss.RandomGenerator(2000+seed); t=time.time(); h.add(X); bt=time.time()-t; del X; r={}
            for ef in (40,100):
                h.hnsw.efSearch=ef; S,I=h.search(Q,10); I=ix[I]; rc=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,T[:,:10])]); r[ef]={"recall":round(float(rc.mean()/10),4),"zero%":round(100*float((rc==0).mean()),3),"fail%":round(100*float((rc<=5).mean()),3),"near%":round(100*float(((rc>5)&(rc<10)).mean()),2),"perfect%":round(100*float((rc==10).mean()),2)}
            out[key]={"must":int(len(must)),"build_s":round(bt,1),"by_ef":r}; json.dump(out,open(fn,"w"),indent=1); print(key,round(bt,1),"s",r,flush=True); del h
print("HAYSTACK_DONE",flush=True)
