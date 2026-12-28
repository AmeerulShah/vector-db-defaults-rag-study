"""The 3,000 most similar passages of EVERY question of one set (for phase_t_transfer.py). Usage: phase_t_top3000all.py <emb_tag> <question set>; low memory (blocks of 30,000 passages)."""
import os, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; tag,qn=sys.argv[1:3]; K=3000; fn=f"{T}/top3000all_{tag}_{qn}.npy"
if os.path.exists(fn): print("exists",fn); sys.exit()
C=np.load({"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(tag,f"{B}/data/nq__{tag}/corpus.npy"),mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/qsets/{qn}__{tag}.npy"); n=len(Q); t=time.time()
bs=np.full((n,K),-9,np.float32); bi=np.full((n,K),-1,np.int32); lo=np.full(n,-9,np.float32)
for s in range(0,N,30000):
    S=Q@np.asarray(C[s:s+30000],np.float32).T
    for j in range(n):                       # only passages above the current 3,000th best can enter
        w=np.where(S[j]>lo[j])[0]
        if len(w)==0: continue
        a=np.concatenate([bs[j],S[j,w]]); b=np.concatenate([bi[j],(w+s).astype(np.int32)]); p=np.argpartition(-a,K-1)[:K]; bs[j]=a[p]; bi[j]=b[p]; lo[j]=bs[j].min()
    if (s//30000)%15==0: print(s,round(time.time()-t),"s",flush=True)
o=np.argsort(-bs,axis=1,kind="stable"); out=np.take_along_axis(bi,o,1); E=np.load(f"{T}/exact_{tag}.npz")[f"{qn}_I"][:,:10]; m=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(out[:,:10],E)]); print("agreement of the first ten with the exact search",m.mean(),m.min()); np.save(fn,out); print("TOP3000ALL_DONE",tag,qn,round(time.time()-t),"s",flush=True)
