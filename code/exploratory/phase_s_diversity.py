"""Phase S4: does a second opinion help? Merge the default lists of two rebuilds, or of two vendors, keep the 10 best by score, and count the queries that still fail."""
import json, os, itertools
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseS"
P=np.load(f"{O}/per_query.npz"); ei=np.load(f"{O}/exact_top200.npz")["idx"][:,:10]; n=len(ei)
def lst(nm): return P[f"idx__{nm}"],P[f"sims__{nm}"]
def rec(I): return np.array([len(set(I[q])&set(ei[q]))/10 for q in range(n)])
def merge(*nms):
    out=np.zeros((n,10),np.int64); L=[lst(x) for x in nms]
    for q in range(n):
        d={}
        for I,S in L:
            for i,s in zip(I[q],S[q]): d[int(i)]=float(s)
        t=sorted(d,key=lambda i:-d[i])[:10]; out[q]=t+[-1]*(10-len(t))
    return out
E=["qdrant","weaviate","chroma","pgvector","milvus"]; res={}
st=lambda r:(round(r.mean(),4),int((r==0).sum()),int((r<=.5).sum()))
print("single / two rebuilds merged / three rebuilds merged : recall, zero, <=0.5")
for e in E:
    a,b,c=[f"{e}__{x}-efdef" for x in ("dflt","dfltrep1","dfltrep2")]; r1=rec(lst(a)[0]); r2=rec(merge(a,b)); r3=rec(merge(a,b,c)); res[e]=[st(r1),st(r2),st(r3)]; print(f"  {e:9s}",*res[e])
F={e:rec(lst(f'{e}__dflt-efdef')[0])<=.5 for e in E}
print("two vendors merged (<=0.5 left; single a, single b, merged, expected if independent)")
for a,b in itertools.combinations(E,2):
    m=rec(merge(f"{a}__dflt-efdef",f"{b}__dflt-efdef")); fa,fb=F[a].sum(),F[b].sum(); res[f"{a}+{b}"]=[int(fa),int(fb),int((m<=.5).sum()),round(fa*fb/n,1)]; print(f"  {a}+{b}",res[f"{a}+{b}"])
al=rec(merge(*[f"{e}__dflt-efdef" for e in E])); res["all5"]=st(al); print("all five merged",st(al))
u=np.sum([F[e] for e in E],0); print("queries failing in k engines:",{k:int((u==k).sum()) for k in range(6)}); res["fail_in_k_engines"]={k:int((u==k).sum()) for k in range(6)}
json.dump(res,open(f"{O}/diversity.json","w"),indent=1)
