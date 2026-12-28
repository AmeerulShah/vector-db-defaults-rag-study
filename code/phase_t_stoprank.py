"""Where does a search end that returns none of the ten closest passages? Rank, in the whole collection, of the best passage that it returned: median over the complete misses of the three white-box builds, and of the three default builds of pgvector. -> results/phaseT/stop_rank.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; S=f"{B}/results/phaseS"
R=np.load(f"{T}/top3000all_bge-small_nq.npy",mmap_mode="r"); P=np.load(f"{S}/per_query.npz"); X=np.load(f"{T}/exact_bge-small.npz")["nq_I"][:,:10]
def ranks(I):      # rank (1 = closest of all) of the best returned passage of every complete miss; 3001 if it is not among the 3,000 closest
    out=[]
    for q,(a,x) in enumerate(zip(I,X)):
        got=set(a.tolist())-{-1}
        if got & set(x.tolist()): continue
        w=np.where(np.isin(np.asarray(R[q]),list(got)))[0]; out.append(int(w[0])+1 if len(w) else 3001)
    return out
w=[r for i in range(3) for r in ranks(np.load(f"{T}/run_bge-small_M16_efc64_b{i}.npz")["nq_ef40_I"])]; p=[r for b in ("dflt","dfltrep1","dfltrep2") for r in ranks(P[f"idx__pgvector__{b}-efdef"])]
o={"white-box: median rank of the best returned passage in complete misses":float(np.median(w)),"pgvector":float(np.median(p)),"n":[len(w),len(p)]}; json.dump(o,open(f"{T}/stop_rank.json","w")); print(o)
