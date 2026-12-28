"""Exact top-100 for the three question sets under one embedding (truth for phase T2)."""
import os, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; tag=sys.argv[1]; K=100
C=np.load({"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(tag,f"{B}/data/nq__{tag}/corpus.npy"),mmap_mode="r"); N=len(C)
Qn=(("marco",) if tag=="marco" else ("nq","triviaqa","popqa")); QL=[np.load(f"{B}/data/qsets/{n}__{tag}.npy") for n in Qn]; Q=np.concatenate(QL); cut=np.cumsum([0]+[len(x) for x in QL])
bs=np.full((len(Q),K),-9,np.float32); bi=np.full((len(Q),K),-1,np.int64); t=time.time()
for s in range(0,N,30000):
    S=Q@np.asarray(C[s:s+30000],dtype=np.float32).T; p=np.argpartition(-S,K-1,axis=1)[:,:K]; ps=np.take_along_axis(S,p,1)
    ms=np.concatenate([bs,ps],1); mi=np.concatenate([bi,p+s],1); o=np.argsort(-ms,axis=1)[:,:K]; bs=np.take_along_axis(ms,o,1); bi=np.take_along_axis(mi,o,1)
    if (s//30000)%20==0: print(s,round(time.time()-t),"s",flush=True)
np.savez_compressed(f"{O}/exact_{tag}.npz",**{f"{n}_I":bi[cut[i]:cut[i+1]] for i,n in enumerate(Qn)},**{f"{n}_S":bs[cut[i]:cut[i+1]] for i,n in enumerate(Qn)}); print("EXACT_DONE",flush=True)
