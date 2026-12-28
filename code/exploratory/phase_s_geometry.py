"""Phase S2: what is different about queries that fail? Uses phaseS/exact_top200.npz + per_query.npz."""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseS"
P=np.load(f"{O}/per_query.npz"); X=np.load(f"{O}/exact_top200.npz"); names=[str(n) for n in P["names"]]; es,ei=X["sim"],X["idx"]; n=len(es)
def rec(name,k=10):
    I=P[f"idx__{name}"]; return np.array([len(set(I[q][:k])&set(ei[q][:k]))/k for q in range(n)])
def auc(s,y):
    y=np.asarray(y,bool); s=np.asarray(s,float); r=np.argsort(np.argsort(s,kind="stable"),kind="stable")+1.0
    # average ties
    o=np.argsort(s,kind="stable"); ss=s[o]; i=0; rk=np.empty(n)
    while i<n:
        j=i
        while j+1<n and ss[j+1]==ss[i]: j+=1
        rk[o[i:j+1]]=(i+j)/2+1; i=j+1
    a=y.sum(); return (rk[y].sum()-a*(a+1)/2)/(a*(n-a)) if 0<a<n else float("nan")
E=["qdrant","weaviate","chroma","pgvector","milvus"]; out={}
print("exact: top1 sim median %.3f, top10 %.3f, top100 %.3f"%(np.median(es[:,0]),np.median(es[:,9]),np.median(es[:,99])))
for e in E:
    nm=f"{e}__dflt-efdef"; r=rec(nm); z=r==0; b=r<=.5; g=r==1; j=names.index(nm); beaten=P["beaten"][:,j]; S=P[f"sims__{nm}"]
    o={"zero":int(z.sum()),"le50":int(b.sum()),
       "exact_top1_sim":[round(float(np.median(es[m,0])),3) for m in (z,b,g)],
       "exact_gap_top1_top100":[round(float(np.median(es[m,0]-es[m,99])),3) for m in (z,b,g)],
       "returned_top1_sim":[round(float(np.median(S[m].max(1))),3) for m in (z,b,g)],
       "shortfall_top1":[round(float(np.median(es[m,0]-S[m].max(1))),3) for m in (z,b,g)],
       "passages_better_than_returned_best_median":[int(np.median(beaten[m])) for m in (z,b,g)],
       "auc_low_returned_top1->le50":round(auc(-S.max(1),b),3),"auc_low_returned_top1->zero":round(auc(-S.max(1),z),3),
       "auc_low_spread->le50":round(auc(-(S.max(1)-np.sort(S,1)[:,0]),b),3),
       "auc_exact_top1->le50":round(auc(-es[:,0],b),3),"auc_exact_gap100->le50":round(auc(-(es[:,0]-es[:,99]),b),3)}
    out[e]=o; print(e,json.dumps(o))
json.dump(out,open(f"{O}/geometry.json","w"),indent=1)
