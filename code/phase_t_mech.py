"""Phase T2: full-scale HNSW in FAISS (2.68M passages) as a white-box twin of the engines' default index.
Builds one graph, sweeps search effort on three question sets, stores level-0 graph, results and distance-computation counts.
Usage: phase_t_mech.py <emb_tag> <M> <efC> <build_id>"""
import json, os, sys, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; os.makedirs(O,exist_ok=True)
tag,M,EFC,bid=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); NT=int(os.environ.get("NT","8")); faiss.omp_set_num_threads(NT)
C=np.load({"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(tag,f"{B}/data/nq__{tag}/corpus.npy"),mmap_mode="r"); N,d=C.shape
QS={n:np.load(f"{B}/data/qsets/{n}__{tag}.npy") for n in (("marco",) if tag=="marco" else ("nq","triviaqa","popqa"))}
name=f"{tag}_M{M}_efc{EFC}_b{bid}"; fn=f"{O}/run_{name}.npz"
if os.path.exists(fn): print("exists",fn); sys.exit()
h=faiss.IndexHNSWFlat(d,M,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=EFC
h.hnsw.rng=faiss.RandomGenerator(1000+bid)          # different level draws per build; thread interleaving differs too
t=time.time(); h.add(np.ascontiguousarray(C)); bt=time.time()-t; print(name,"built",round(bt),"s",flush=True)
out={}; meta={"name":name,"build_s":round(bt),"threads":NT,"ndis_per_q":{}}
for qn,Q in QS.items():
    for ef in (10,20,40,64,100,128,256,512,1024,2048):
        h.hnsw.efSearch=ef; faiss.cvar.hnsw_stats.reset(); t=time.time(); S,I=h.search(Q,10); dt=time.time()-t
        out[f"{qn}_ef{ef}_I"]=I.astype(np.int32); out[f"{qn}_ef{ef}_S"]=S; meta["ndis_per_q"][f"{qn}_ef{ef}"]=round(faiss.cvar.hnsw_stats.ndis/len(Q),1); meta.setdefault("ms_per_q_1thread_equiv",{})[f"{qn}_ef{ef}"]=round(1000*dt*NT/len(Q),3)
    print(qn,"swept",flush=True)
off=faiss.vector_to_array(h.hnsw.offsets).astype(np.int64); nb=faiss.vector_to_array(h.hnsw.neighbors); m0=2*M
g=np.empty((N,m0),np.int32)
for s in range(0,N,200000):
    o=off[s:min(s+200000,N)]; g[s:s+len(o)]=nb[(o[:,None]+np.arange(m0)[None,:])]
np.save(f"{O}/graph_{name}.npy",g); meta["entry_point"]=int(h.hnsw.entry_point); meta["max_level"]=int(h.hnsw.max_level)
np.savez_compressed(fn,**out); json.dump(meta,open(f"{O}/meta_{name}.json","w"),indent=1); print("MECH_DONE",name,meta["ndis_per_q"],flush=True)
