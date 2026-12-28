"""Phase T3b: why these questions fail. For a question, rank all passages by similarity. The search can only enter the K best passages through a link that starts outside them;
door(K) = rank of the best outside passage with a link into the top K; moat(K) = door(K) - K = how many outside passages are more attractive than the first way in.
The widest moat over K is computed from the finished graph alone (no search is run) and compared with the effort each question really needed.
(One-sided form of 'Escape Hardness', Hua et al. 2025.) Usage: phase_t_moat.py <run_name> <emb_tag> <qset>"""
import json, os, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; name,tag,qn=sys.argv[1:4]; L=3000
C=np.load(f"{B}/data/nq/corpus.npy" if tag=="bge-small" else f"{B}/data/nq__{tag}/corpus.npy",mmap_mode="r"); N=len(C); Q=np.load(f"{B}/data/qsets/{qn}__{tag}.npy"); n=len(Q)
tf=f"{O}/top{L}_{tag}_{qn}.npy"; t=time.time()
if os.path.exists(tf): TI=np.load(tf)
else:
    bs=np.full((n,L),-9,np.float32); bi=np.zeros((n,L),np.int32)
    for s in range(0,N,16000):
        S=Q@np.asarray(C[s:s+16000]).T; k=min(L,S.shape[1]); m=S>bs[:,[-1]]      # only rows that can change
        for q in np.where(m.any(1))[0]:
            j=np.where(m[q])[0]; ms=np.concatenate([bs[q],S[q,j]]); mi=np.concatenate([bi[q],(j+s).astype(np.int32)]); o=np.argpartition(-ms,L-1)[:L]; w=int(ms[o].argmin()); o[[w,-1]]=o[[-1,w]]; bs[q]=ms[o]; bi[q]=mi[o]
        if (s//16000)%40==0: print(s,round(time.time()-t),"s",flush=True)
    o=np.argsort(-bs,axis=1); TI=np.take_along_axis(bi,o,1); np.save(tf,TI)
print("top lists",round(time.time()-t),"s",flush=True)
g=np.load(f"{O}/graph_{name}.npy"); X=np.load(f"{O}/exact_{tag}.npz")[f"{qn}_I"][:,:10]; R=np.load(f"{O}/run_{name}.npz"); efs=(10,20,40,64,100,128,256,512,1024,2048)
rec={ef:np.array([len(set(a)&set(b))/10 for a,b in zip(R[f"{qn}_ef{ef}_I"],X)]) for ef in efs}; need=np.full(n,4096); 
for ef in reversed(efs): need[rec[ef]>.5]=ef
rank=np.full(N,L+1,np.int32); moat=np.zeros(n,np.int32); atK=np.zeros(n,np.int32); indoors=np.zeros(n,np.int32)
for q in range(n):
    ids=TI[q]; rank[ids]=np.arange(1,L+1); G=np.asarray(g[ids])
    r=np.where(G>=0,rank[np.maximum(G,0)],L+1); m=r.min(1)                         # best-ranked target each passage links to
    door=np.full(L+2,L+1,np.int64); lo=np.full(L+2,L+1,np.int64)
    # door(K)=min{r>K : m(r)<=K}: sweep r from L down to 1, writing r on [m(r), r-1]
    for rr in range(L,1,-1):
        a=m[rr-1]
        if a<rr: door[a:rr]=rr
    K=np.arange(1,L//2+1); w=door[1:L//2+1]-K; j=int(w.argmax()); moat[q]=w[j]; atK[q]=K[j]; rank[ids]=L+1
    if q%500==0: print("moat",q,round(time.time()-t),"s",flush=True)
def auc(s,y):
    r=np.argsort(np.argsort(s,kind="stable"),kind="stable")+1.0
    u,inv,c=np.unique(s,return_inverse=True,return_counts=True); cs=np.cumsum(c); r=(cs-(c-1)/2)[inv]
    a=y.sum(); return round(float((r[y].sum()-a*(a+1)/2)/(a*(len(y)-a))),4) if 0<a<len(y) else None
def spear(a,b):
    f=lambda s:(lambda u,i,c:(np.cumsum(c)-(c-1)/2)[i])(*np.unique(s,return_inverse=True,return_counts=True)); x,y=f(a),f(b); return round(float(np.corrcoef(x,y)[0,1]),4)
out={"run":name,"qset":qn,"n":n,"spearman_moat_vs_needed_effort":spear(moat,need)}
for ef in (40,100,512):
    f=rec[ef]<=.5; z=rec[ef]==0; ok=rec[ef]==1; med=lambda a,m:float(np.median(a[m])) if m.any() else None
    out[f"ef{ef}"]={"n_fail":int(f.sum()),"n_zero":int(z.sum()),"moat_median[zero,fail,perfect]":[med(moat,m) for m in (z,f,ok)],"island_size_K[zero,fail,perfect]":[med(atK,m) for m in (z,f,ok)],"share_moat>=ef%[zero,fail,perfect]":[round(100*float((moat[m]>=ef).mean()),1) if m.any() else None for m in (z,f,ok)],
        "auc_moat->fail":auc(moat,f),"auc_moat->zero":auc(moat,z),"fail_rate_by_moat":{b:[int(m.sum()),round(100*float(f[m].mean()),1),round(100*float(z[m].mean()),1)] for b,m in (("<=10",moat<=10),("11-20",(moat>10)&(moat<=20)),("21-40",(moat>20)&(moat<=40)),("41-100",(moat>40)&(moat<=100)),("101-300",(moat>100)&(moat<=300)),(">300",moat>300)) if m.any()}}
json.dump(out,open(f"{O}/moat_{name}_{qn}.json","w"),indent=1); np.savez_compressed(f"{O}/moat_{name}_{qn}.npz",moat=moat,atK=atK,need=need); print(json.dumps(out,indent=1)); print("MOAT_DONE",flush=True)
