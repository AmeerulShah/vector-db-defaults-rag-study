"""Phase T: a second KIND of index on the same 2.68M passages. Cluster index (IVF) with pgvector's documented sizing (lists = sqrt(rows)); records top-10 for a sweep of probes.
Question answered: do the questions that fail in the graph index also fail in an index that searches in a different way? Usage: phase_t_ivf.py <emb_tag> <build_id>"""
import json, os, sys, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; tag,bid=sys.argv[1],int(sys.argv[2]); NT=int(os.environ.get("NT","8")); faiss.omp_set_num_threads(NT)
C=np.load({"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(tag,f"{B}/data/nq__{tag}/corpus.npy"),mmap_mode="r"); N,d=C.shape; nl=int(round(N**.5)); fn=f"{O}/ivf_{tag}_L{nl}_b{bid}.npz"
if os.path.exists(fn): print("exists",fn); sys.exit()
rng=np.random.default_rng(bid); tr=np.asarray(C[np.sort(rng.choice(N,nl*200,replace=False))],np.float32); t=time.time()
q=faiss.IndexFlatIP(d); ix=faiss.IndexIVFFlat(q,d,nl,faiss.METRIC_INNER_PRODUCT); ix.cp.seed=1234+bid; ix.cp.niter=10; ix.train(tr); del tr; print("trained",round(time.time()-t),"s",flush=True)
for s in range(0,N,200000): ix.add(np.ascontiguousarray(C[s:s+200000]))
print("added",round(time.time()-t),"s",flush=True); out={}; meta={"nlist":nl,"build":bid,"ndis_per_q":{}}
for qn in (("marco",) if tag=="marco" else ("nq","triviaqa","popqa")):
    Q=np.load(f"{B}/data/qsets/{qn}__{tag}.npy")
    for p in (1,2,4,8,12,16,24,32,40,64,128,256):
        ix.nprobe=p; faiss.cvar.indexIVF_stats.reset(); S,I=ix.search(Q,10); out[f"{qn}_p{p}_I"]=I.astype(np.int32); out[f"{qn}_p{p}_S"]=S; meta["ndis_per_q"][f"{qn}_p{p}"]=round(faiss.cvar.indexIVF_stats.ndis/len(Q),1)
    print(qn,"swept",round(time.time()-t),"s",flush=True)
np.savez_compressed(fn,**out); json.dump(meta,open(fn[:-4]+".json","w"),indent=1); print("IVF_DONE",fn,flush=True)
