"""Phase S7: main-table statistics from stored NQ runs (bge-small, first default build): failure shares, answer loss by group with 95% bootstrap intervals,
guard vs default / vs uniform effort with exact McNemar per generator (Holm within the family), persistence and cross-product overlap."""
import json, os, math
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseS"; R=f"{B}/results/nq/"
P=np.load(f"{O}/per_query.npz"); ei=np.load(f"{O}/exact_top200.npz")["idx"][:,:10]; n=len(ei); qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]
G=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; E=["qdrant","weaviate","chroma","pgvector","milvus"]; A={}
def acc(run):
    if run not in A:
        M=np.full((4,n),np.nan)
        for gi,g in enumerate(G):
            a=json.load(open(f"{R}answers_{g}/{run}__k10.json"))
            for q,k in enumerate(qid):
                if k in a: M[gi,q]=a[k]["contains"]
        A[run]=M
    return A[run]
rec=lambda nm:np.array([len(set(P[f"idx__{nm}"][q])&set(ei[q]))/10 for q in range(n)])
ex=acc("exact__default"); h=~np.isnan(ex[0]); H=np.where(h)[0]; rng=np.random.default_rng(7); boot=rng.integers(0,len(H),(10000,len(H)))
def ci(d): d=d[H]; m=d[boot].mean(1); return [round(100*float(d.mean()),2)]+[round(100*float(x),2) for x in np.percentile(m,[2.5,97.5])]
def mcn(b,c):
    m=b+c; k=min(b,c)
    if m==0: return 1.0
    return min(1.0,2*sum(math.comb(m,i) for i in range(k+1))/2**m)
def holm(p):
    o=np.argsort(p); q=np.empty(len(p)); run=0
    for r,i in enumerate(o): run=max(run,(len(p)-r)*p[i]); q[i]=min(1,run)
    return q
out={"n_queries":n,"n_with_answers":int(h.sum()),"exact_accuracy_per_model":[round(100*float(np.nanmean(ex[g])),1) for g in range(4)]}; fam=[]
for e in E:
    d,u=f"{e}__dflt-efdef",f"{e}__dflt-ef512"; r=rec(d); ad,au=acc(d),acc(u); s=P[f"sims__{d}"].max(1); o={"recall":round(float(r.mean()),3),"zero_pct":round(100*float((r==0).mean()),2),"fail_pct":round(100*float((r<=.5).mean()),2),"near_pct":round(100*float(((r>.5)&(r<1)).mean()),1),"perfect_pct":round(100*float((r==1).mean()),1)}
    D=(ad-ex).mean(0); o["loss_pts_ci"]=ci(np.nan_to_num(D))
    for nm,m in (("zero",r==0),("part",(r>0)&(r<=.5)),("near",(r>.5)&(r<1)),("perfect",r==1)):
        mm=m&h; o[f"{nm}: share%, acc exact%, acc default%, contribution pts"]=[round(100*float(mm.sum()/h.sum()),2),round(100*float(ex[:,mm].mean()),1) if mm.any() else None,round(100*float(ad[:,mm].mean()),1) if mm.any() else None,round(100*float((ad-ex)[:,mm].sum()/4/h.sum()),2)]
    for p in (5,10,15,20):
        fl=s<=np.quantile(s,p/100); ag=np.where(fl,au,ad); o[f"guard{p} loss_ci"]=ci(np.nan_to_num((ag-ex).mean(0))); rg=np.where(fl,rec(u),r); o[f"guard{p} fail%,zero%,recall"]=[round(100*float((rg<=.5).mean()),2),round(100*float((rg==0).mean()),2),round(float(rg.mean()),3)]
    for ef in (40,64,128,256,512):
        f=f"{e}__dflt-ef{ef}"
        if os.path.exists(f"{R}answers_qwen25-3b/{f}__k10.json"): o[f"uniform ef{ef} loss_ci"]=ci(np.nan_to_num((acc(f)-ex).mean(0)))
    fl=s<=np.quantile(s,.10); ag=np.where(fl,au,ad)
    for g in range(4):
        b=int(((ag[g]==1)&(ad[g]==0))[h].sum()); c=int(((ag[g]==0)&(ad[g]==1))[h].sum()); fam.append((e,G[g],b,c,mcn(b,c)))
    out[e]=o; print(e,json.dumps(o,indent=0).replace("\n"," "))
q=holm(np.array([x[4] for x in fam])); out["guard10_vs_default_mcnemar"]=[[*x[:4],float(x[4]),float(y)] for x,y in zip(fam,q)]
for x,y in zip(fam,q): print("guard10 vs default",x[0],x[1],"gained",x[2],"lost",x[3],"p_holm %.2g"%y)
json.dump(out,open(f"{O}/stats.json","w"),indent=1)
