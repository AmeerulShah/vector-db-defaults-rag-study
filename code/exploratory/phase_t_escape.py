"""Phase T3c: where a failed search stops, how far down the ranking does the way out lead?
Start at the best passage the failed search returned; move along the index links, always taking the best-ranked reachable passage next, until a true top-10 passage is reached.
Escape rank = worst rank that had to be used on the way (Escape Hardness of Hua et al. 2025, start -> true top-10). A search that keeps ef candidates cannot follow a way out that leads far beyond ef.
Control: questions answered perfectly, started from a passage of the same rank as the failed searches stopped at. Usage: phase_t_escape.py <run> <tag> <qset> [ef]"""
import heapq, json, os, sys
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; name,tag,qn=sys.argv[1:4]; ef=int(sys.argv[4]) if len(sys.argv)>4 else 40
TI=np.load(f"{O}/top3000_{tag}_{qn}.npy"); L=TI.shape[1]; g=np.load(f"{O}/graph_{name}.npy",mmap_mode="r"); N=len(g); X=np.load(f"{O}/exact_{tag}.npz")[f"{qn}_I"][:,:10]; I=np.load(f"{O}/run_{name}.npz")[f"{qn}_ef{ef}_I"]; n=len(X)
rec=np.array([len(set(a)&set(b))/10 for a,b in zip(I,X)]); rank=np.full(N,L+1,np.int32)
def escape(q,start):
    """start: rank (1-based). returns worst rank used, number of passages opened; L+1 if no way out within the 3000 best"""
    ids=TI[q]; rank[ids]=np.arange(1,L+1); G=np.asarray(g[ids]); R=np.where(G>=0,rank[np.maximum(G,0)],L+1); rank[ids]=L+1
    seen=np.zeros(L+2,bool); seen[start]=True; h=[start]; worst=0; pops=0
    while h:
        r=heapq.heappop(h); worst=max(worst,r); pops+=1
        if r<=10: return worst,pops
        for u in R[r-1]:
            if u<=L and not seen[u]: seen[u]=True; heapq.heappush(h,int(u))
    return L+1,pops
z=np.where(rec==0)[0]; f=np.where((rec>0)&(rec<=.5))[0]; ok=np.where(rec==1)[0]; pos=lambda q:(lambda w:int(w[0])+1 if len(w) else L+1)(np.where(np.isin(TI[q],I[q]))[0])
st=np.array([pos(q) for q in z]); inside=st<=L; e=np.array([escape(q,s) if s<=L else (L+1,0) for q,s in zip(z,st)]); rng=np.random.default_rng(0)
cq=rng.choice(ok,min(1000,len(ok)),replace=False); cs=rng.choice(st[inside],len(cq)); c=np.array([escape(q,int(s)) for q,s in zip(cq,cs)])
q3=lambda a:[int(x) for x in np.percentile(a,[25,50,75,90])]
out={"run":name,"qset":qn,"ef":ef,"n_zero":len(z),"stop_rank_quartiles":q3(st),"failed: escape_rank p25/50/75/90":q3(e[:,0]),"control: escape_rank p25/50/75/90":q3(c[:,0]),"failed: passages_opened":q3(e[:,1]),"control: passages_opened":q3(c[:,1]),
     "share escape rank > ef (failed, control) %":[round(100*float((e[:,0]>ef).mean()),1),round(100*float((c[:,0]>ef).mean()),1)],"share escape rank > 10x ef (failed, control) %":[round(100*float((e[:,0]>10*ef).mean()),1),round(100*float((c[:,0]>10*ef).mean()),1)],"share no way out within 3000 (failed, control) %":[round(100*float((e[:,0]>L).mean()),1),round(100*float((c[:,0]>L).mean()),1)]}
print(json.dumps(out,indent=1)); json.dump(out,open(f"{O}/escape_{name}_{qn}_ef{ef}.json","w"),indent=1); np.savez_compressed(f"{O}/escape_{name}_{qn}_ef{ef}.npz",zq=z,start=st,esc=e,cq=cq,cstart=cs,cesc=c)
