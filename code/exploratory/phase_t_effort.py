"""A test of the cause that can fail. If a complete miss happens because the way to the right passages leads through a pocket of better-ranked wrong passages, then the size of that pocket, read from the links alone,
must predict how much search effort repairs the question. Pocket size P: start from the ten passages the failed search returned, always open the best-ranked passage that can be reached; P = how many passages have been opened when the
worst-ranked passage on the way to the first right passage is opened (a search that keeps ef passages gets through if ef >= P). Observed: smallest effort in the sweep that returns at least one right passage. No parameter is fitted.
Usage: phase_t_effort.py -> results/phaseT/effort.json (all white-box builds with a stored graph)"""
import glob, heapq, json, os, re
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; EF=(64,100,128,256,512,1024,2048); out={}; pool=[]
def spear(a,b):
    r=lambda x:(lambda u,i,c:((np.cumsum(c)-(c-1)/2)[i]))(*np.unique(x,return_inverse=True,return_counts=True)); a,b=r(a),r(b); return float(np.corrcoef(a,b)[0,1])
for gf in sorted(glob.glob(f"{T}/graph_*_b*.npy")):
    name=re.search(r"graph_(.+)\.npy",gf)[1]; tag=name.split("_M")[0]; g=np.load(gf,mmap_mode="r"); N=len(g); R=np.load(f"{T}/run_{name}.npz"); X=np.load(f"{T}/exact_{tag}.npz"); rank=np.full(N,99999,np.int32)
    for qn in (("marco",) if tag=="marco" else ("nq","triviaqa","popqa")):
        tf=f"{T}/top3000_{tag}_{qn}.npy"
        if not os.path.exists(tf): continue
        TI=np.load(tf,mmap_mode="r"); L=TI.shape[1]; E=X[f"{qn}_I"][:,:10]; H={ef:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(R[f"{qn}_ef{ef}_I"],E)]) for ef in (40,)+EF}; z=np.where(H[40]==0)[0]; P=[]; O=[]; SR=[]; WR=[]
        for q in z:
            ids=np.asarray(TI[q]); rank[ids]=np.arange(1,L+1); s=[int(rank[i]) for i in R[f"{qn}_ef40_I"][q] if rank[i]<=L]; G=None; seen=set(s); h=list(s); heapq.heapify(h); pops=0; worst=0; pos=L+1; ok=False
            while h:
                r=heapq.heappop(h); pops+=1
                if r>worst: worst=r; pos=pops
                if r<=10: ok=True; break
                for u in g[ids[r-1]]:
                    if u>=0:
                        k=int(rank[u])
                        if k<=L and k not in seen: seen.add(k); heapq.heappush(h,k)
            rank[ids]=99999; P.append(pos if ok else 10**6); WR.append(worst if ok else 10**6); SR.append(min(s) if s else L+1); O.append(next((ef for ef in EF if H[ef][q]>0),4096))
        P,O,SR,WR=map(np.array,(P,O,SR,WR)); r={"n":len(z),"pocket size p25/50/75/90":[int(x) for x in np.percentile(P,[25,50,75,90])],"spearman pocket size vs effort that repairs":round(spear(P,O),3),"spearman rank of stop passage vs effort":round(spear(SR,O),3),"spearman worst rank vs effort":round(spear(WR,O),3),
            "repaired % by effort: predicted, observed, agreement":{str(ef):[round(100*float((P<=ef).mean()),1),round(100*float((O<=ef).mean()),1),round(100*float(((P<=ef)==(O<=ef)).mean()),1)] for ef in EF}}
        out[f"{name}|{qn}"]=r; pool.append(np.stack([P,O,SR,WR])); print(name,qn,json.dumps(r),flush=True)
A=np.concatenate(pool,1); out["all"]={"n":A.shape[1],"spearman pocket":round(spear(A[0],A[1]),3),"spearman stop rank":round(spear(A[2],A[1]),3),"spearman worst rank":round(spear(A[3],A[1]),3),"repaired % by effort: predicted, observed, agreement":{str(ef):[round(100*float((A[0]<=ef).mean()),1),round(100*float((A[1]<=ef).mean()),1),round(100*float(((A[0]<=ef)==(A[1]<=ef)).mean()),1)] for ef in EF}}
json.dump(out,open(f"{T}/effort.json","w"),indent=1); print("ALL",json.dumps(out["all"]))
