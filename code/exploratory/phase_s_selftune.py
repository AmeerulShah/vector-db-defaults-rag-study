"""Can the guard set its own share? The second search shows whether the first had failed (at most 5 of 10 passages in common), so the yield of each score band is visible without any correct answers.
Rule: go down the score ranking in bands of 5% and stop when fewer than TAU of the searches in the band were repaired."""
import json, os, sys
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); P=np.load(f"{B}/results/phaseS/per_query.npz"); ei=np.load(f"{B}/results/phaseS/exact_top200.npz")["idx"][:,:10]
def ov(A,C): return np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(A,C)])
def bands(D,U,s,E,name):
    n=len(D); o=np.argsort(s,kind="stable"); c=ov(D,U); hd=ov(D,E); hu=ov(U,E); st=n//20; rows=[]
    for b in range(20):
        i=o[b*st:(b+1)*st if b<19 else n]; rows.append((round(100*float((c[i]<=5).mean()),1),round(100*float((hd[i]<=5).mean()),1)))
    out=[]
    for tau in (.05,.10,.20):
        k=0
        while k<20 and rows[k][0]>=100*tau: k+=1
        k=max(1,min(20,k+1)); fl=np.zeros(n,bool); fl[o[:k*st if k<20 else n]]=True; hg=np.where(fl,hu,hd); out.append((tau,k*5,round(float(hd.mean()/10),3),round(float(hg.mean()/10),3),round(100*float((hd<=5).mean()),2),round(100*float((hg<=5).mean()),2),round(100*float((hd==0).mean()),2),round(100*float((hg==0).mean()),2),round(float(hu.mean()/10),3),round(100*float((hu<=5).mean()),2)))
    print(name,"repair% per 5% band:",[r[0] for r in rows]," true fail%:",[r[1] for r in rows]); [print("    tau",*x) for x in out]
print("tau, share searched, recall D->G, fail% D->G, zero% D->G, recall U512, fail% U512")
for e in ("qdrant","weaviate","chroma","pgvector","milvus"): bands(P[f"idx__{e}__dflt-efdef"],P[f"idx__{e}__dflt-ef512"],P[f"sims__{e}__dflt-efdef"].max(1),ei,e+" nq")
X=np.load(f"{B}/results/phaseT/exact_bge-small.npz"); r=np.load(f"{B}/results/phaseT/run_bge-small_M16_efc64_b0.npz")
for q in ("nq","triviaqa","popqa"): bands(r[f"{q}_ef40_I"],r[f"{q}_ef512_I"],r[f"{q}_ef40_S"].max(1),X[f"{q}_I"][:,:10],"whitebox "+q)
f=f"{B}/results/phaseV/bge-small__qdrant__v1.npz"
if os.path.exists(f):
    z=np.load(f)
    for q in ("nq","triviaqa","popqa"): bands(z[f"{q}_D_I"],z[f"{q}_U512_I"],z[f"{q}_D_S"][:,0],X[f"{q}_I"][:,:10],"qdrant v1 "+q)
