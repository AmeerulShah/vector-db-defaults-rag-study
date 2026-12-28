"""The 3,000 most similar passages of every question that is a complete miss in at least one white-box build (needed by phase_t_effort.py). Usage: phase_t_top3000.py <emb_tag>"""
import glob, os, sys, time
import numpy as np, faiss
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; tag=sys.argv[1]; faiss.omp_set_num_threads(int(os.environ.get("NT","8"))); K=3000
C=np.load({"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(tag,f"{B}/data/nq__{tag}/corpus.npy"),mmap_mode="r"); N,d=C.shape; X=np.load(f"{T}/exact_{tag}.npz"); t=time.time()
for qn in (("marco",) if tag=="marco" else ("nq","triviaqa","popqa")):
    fn=f"{T}/top3000_{tag}_{qn}.npy"
    if os.path.exists(fn): print("exists",fn); continue
    E=X[f"{qn}_I"][:,:10]; z=np.zeros(len(E),bool)
    for f in glob.glob(f"{T}/run_{tag}_M*_b*.npz"): I=np.load(f)[f"{qn}_ef40_I"]; z|=np.array([not(set(a.tolist())&set(b.tolist())) for a,b in zip(I,E)])
    q=np.where(z)[0]; Q=np.load(f"{B}/data/qsets/{qn}__{tag}.npy")[q]; bs=np.full((len(q),K),-9,np.float32); bi=np.full((len(q),K),-1,np.int64)
    for s in range(0,N,200000):
        S=Q@np.asarray(C[s:s+200000],np.float32).T; p=np.argpartition(-S,K-1,axis=1)[:,:K]; ms=np.concatenate([bs,np.take_along_axis(S,p,1)],1); mi=np.concatenate([bi,p+s],1); o=np.argpartition(-ms,K-1,axis=1)[:,:K]; bs=np.take_along_axis(ms,o,1); bi=np.take_along_axis(mi,o,1)
    o=np.argsort(-bs,axis=1); bi=np.take_along_axis(bi,o,1); out=np.full((len(E),K),-1,np.int32); out[q]=bi; assert all(set(out[j][:10].tolist())==set(E[j].tolist()) or len(set(out[j][:10].tolist())&set(E[j].tolist()))>=8 for j in q); np.save(fn,out); print(tag,qn,len(q),"questions",round(time.time()-t),"s",flush=True)
print("TOP3000_DONE",flush=True)
