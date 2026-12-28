"""Phase T3: why do these queries fail? For every query take the exact top-10 (the target) and look at the finished index graph:
which passages OUTSIDE the target have an edge INTO it (doors)? If the best door ranks far below the search effort, a search of that effort cannot find the target.
Usage: phase_t_gateway.py <run_name> <emb_tag> [qset]"""
import json, os, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"
name,tag=sys.argv[1],sys.argv[2]; qn=sys.argv[3] if len(sys.argv)>3 else "nq"
C=np.load(f"{B}/data/nq/corpus.npy" if tag=="bge-small" else f"{B}/data/nq__{tag}/corpus.npy",mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/qsets/{qn}__{tag}.npy")
X=np.load(f"{O}/exact_{tag}.npz"); EI,ES=X[f"{qn}_I"],X[f"{qn}_S"]; R=np.load(f"{O}/run_{name}.npz"); g=np.load(f"{O}/graph_{name}.npy",mmap_mode="r"); n=len(Q)
T=EI[:,:10]; isT=np.zeros(N,bool); isT[T.ravel()]=True; src=[];dst=[]; indeg=np.zeros(N,np.int32)
for s in range(0,N,200000):
    G=np.asarray(g[s:s+200000]); ok=G>=0; np.add.at(indeg,G[ok],1) if False else None
    indeg+=np.bincount(G[ok],minlength=N).astype(np.int32); m=np.zeros_like(ok); m[ok]=isT[G[ok]]; a,b=np.nonzero(m); src.append((a+s).astype(np.int32)); dst.append(G[a,b])
src=np.concatenate(src); dst=np.concatenate(dst); o=np.argsort(dst,kind="stable"); src,dst=src[o],dst[o]; ud,st=np.unique(dst,return_index=True); en=np.append(st[1:],len(dst)); pos={int(v):(int(a),int(b)) for v,a,b in zip(ud,st,en)}
print("edges into targets",len(src),"unreachable (in-degree 0) passages in corpus",int((indeg==0).sum()),flush=True)
door=np.full(n,-9,np.float32); ndoor=np.zeros(n,np.int32); doorid=np.full(n,-1,np.int64)
for s in range(0,n,200):
    W=[]; 
    for q in range(s,min(s+200,n)):
        t=set(map(int,T[q])); w=[src[slice(*pos[v])] for v in t if v in pos]; w=np.unique(np.concatenate(w)) if w else np.zeros(0,np.int32); W.append(w[~np.isin(w,T[q])])
    u=np.unique(np.concatenate(W)) if W else np.zeros(0,np.int32); V=np.asarray(C[u])
    for j,w in enumerate(W):
        if len(w)==0: continue
        z=V[np.searchsorted(u,w)]@Q[s+j]; k=int(z.argmax()); door[s+j]=z[k]; doorid[s+j]=w[k]; ndoor[s+j]=len(w)
rank=np.zeros(n,np.int64); t0=time.time()
for s in range(0,N,16000): rank+=((Q@np.asarray(C[s:s+16000]).T)>door[:,None]+1e-6).sum(1)
rank+=1; print("rank pass",round(time.time()-t0),"s",flush=True)
rec=lambda ef:np.array([len(set(R[f"{qn}_ef{ef}_I"][q])&set(T[q]))/10 for q in range(n)])
efs=(10,20,40,64,100,128,256,512,1024,2048); RR={ef:rec(ef) for ef in efs}
need=np.full(n,99999); 
for ef in reversed(efs): need[RR[ef]>.5]=ef          # smallest effort (scanning down) at which the query stops failing
from scipy.stats import spearmanr
def auc(s,y):
    from scipy.stats import rankdata
    r=rankdata(s); a=y.sum(); return float((r[y].sum()-a*(a+1)/2)/(a*(len(y)-a))) if 0<a<len(y) else None
out={"n":n,"unreachable_passages":int((indeg==0).sum()),"by_ef":{ef:{"recall":round(float(RR[ef].mean()),4),"zero":int((RR[ef]==0).sum()),"le50":int((RR[ef]<=.5).sum())} for ef in efs}}
for ef in (40,100):
    f=RR[ef]<=.5; z=RR[ef]==0; ok=RR[ef]==1
    out[f"ef{ef}"]={"door_rank_median[zero,le50,perfect]":[float(np.median(rank[m])) if m.any() else None for m in (z,f,ok)],"door_rank_p90":[float(np.percentile(rank[m],90)) if m.any() else None for m in (z,f,ok)],
        "share_door_beyond_ef%":[round(100*float((rank[m]>ef).mean()),1) if m.any() else None for m in (z,f,ok)],"n_doors_median":[float(np.median(ndoor[m])) if m.any() else None for m in (z,f,ok)],
        "target_indegree_median":[float(np.median(indeg[T[m]].mean(1))) if m.any() else None for m in (z,f,ok)],"auc_door_rank->le50":auc(rank,f),"auc_door_rank->zero":auc(rank,z),"auc_n_doors->le50":auc(-ndoor,f),"auc_indeg->le50":auc(-indeg[T].mean(1),f),
        "fail_rate_by_door_rank":{b:[int(m.sum()),round(100*float(f[m].mean()),2)] for b,m in {"11-20":rank<=20,"21-40":(rank>20)&(rank<=40),"41-100":(rank>40)&(rank<=100),"101-300":(rank>100)&(rank<=300),"301-1000":(rank>300)&(rank<=1000),">1000":rank>1000}.items() if m.any()}}
out["spearman_door_rank_vs_needed_effort"]=float(spearmanr(rank,need)[0])
json.dump(out,open(f"{O}/gateway_{name}_{qn}.json","w"),indent=1); np.savez_compressed(f"{O}/gateway_{name}_{qn}.npz",rank=rank,door=door,ndoor=ndoor,doorid=doorid,need=need,indegT=indeg[T]); print(json.dumps(out,indent=1)); print("GATEWAY_DONE",flush=True)
