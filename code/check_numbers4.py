"""Fourth part of the independent check (see check_numbers.py): random loading order in all products, answerable questions, searches with a changed top five. Recomputed from the raw result lists with plain loops, no code shared with the analysis scripts."""
import json, math, os, random, statistics as st
import numpy as np
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=ROOT+"/results/phaseT/"; V=ROOT+"/results/phaseV/"; S=ROOT+"/results/phaseS/"; PRODUCTS=("qdrant","weaviate","chroma","milvus","pgvector")
say=lambda where,text:print(f"{where:12s} {text}",flush=True)
X=np.load(T+"exact_bge-small.npz"); truth={q:[[int(i) for i in r[:10]] for r in X[q+"_I"]] for q in ("nq","triviaqa","popqa")}; score10=[float(r[9]) for r in X["nq_S"]]
missed=lambda lists,t:[t[q][0] not in {int(i) for i in lists[q]} for q in range(len(t))]
pct=lambda f:100*sum(f)/len(f); column=lambda a:[float(x) for x in (a[:,0] if a.ndim==2 else a)]
def lowest(values,part): v=sorted(values); x=(len(v)-1)*part; k=int(x); return v[k]+(v[min(k+1,len(v)-1)]-v[k])*(x-k)
def sign(b,c): n=b+c; return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
again=lambda a,b:100*sum(x and y for x,y in zip(a,b))/sum(a)
old=np.load(S+"per_query.npz")
for e in PRODUCTS:
    z=np.load(f"{V}x_{e}__shuffled.npz"); t=truth["nq"]; new=missed(z["nq_D_I"],t); prev=[missed(old[f"idx__{e}__{b}-efdef"],t) for b in ("dflt","dfltrep1","dfltrep2")]; near=[]
    for p in prev:                                   # ten questions that did not fail, five on each side in the similarity of the tenth closest passage
        fine=sorted((score10[q],q) for q in range(len(t)) if not p[q]); res=[]
        for q in range(len(t)):
            if p[q]:
                k=sum(1 for s,i in fine if (s,i)<(score10[q],q)); pick=fine[max(0,k-5):k+5]; res.append(sum(new[i] for _,i in pick)/len(pick))
        near.append(100*st.mean(res))
    say("Section 4.2",f"{e}, random order: blind {pct(new):.1f}% (default order {st.mean(pct(p) for p in prev):.1f}%), old ones that recur {st.mean(again(p,new) for p in prev):.0f}%, same order {st.mean(again(a,b) for a in prev for b in prev if a is not b):.0f}%, equally distant passages {st.mean(near):.0f}%")
    say("Section 4.2",f"{e}, other sets: "+", ".join(f"{q} {st.mean(again(missed(np.load(f'{V}bge-small__{e}__{b}.npz')[q+'_D_I'],truth[q]),missed(z[q+'_D_I'],truth[q])) for b in ('v1','v5')):.0f}%" for q in ("triviaqa","popqa")))
P={}
for q in ("triviaqa","popqa"):
    keep=json.load(open(f"{ROOT}/data/qsets/{q}__bge-small_answerable.json"))
    for e in PRODUCTS:
        z=next(x for x in (np.load(f"{V}bge-small__{e}__{b}.npz") for b in ("v6","v5") if os.path.exists(f"{V}bge-small__{e}__{b}.npz")) if q+"_EQ_I" in x.files); d=column(z[q+"_D_S"]); a,b,u=[missed(z[f"{q}_{k}_I"],truth[q]) for k in ("D","U512","EQ")]; left=[]; P[q,e]=[]
        for seed in range(100):
            cut=lowest([d[i] for i in random.Random(1000+seed).sample(keep,len(keep)//2)],.10); g={i:(b[i] if d[i]<=cut else a[i]) for i in keep}; left.append(100*sum(g.values())/len(keep)); P[q,e].append(sign(sum(g[i] and not u[i] for i in keep),sum(u[i] and not g[i] for i in keep)))
        say("Table 7",f"{q}, {e}: {len(keep)} questions, default {pct([a[i] for i in keep]):.1f}%, guard {st.mean(left):.1f}%, uniform effort {pct([u[i] for i in keep]):.1f}%, difference {st.mean(left)-pct([u[i] for i in keep]):+.1f}")
four=[k for k in P if k[1]!="weaviate"]; hit={k:0 for k in four}
for i in range(100):
    for r,k in enumerate(sorted(four,key=lambda k:P[k][i])):
        if (len(four)-r)*P[k][i]>=.05: break
        hit[k]+=1
say("Table 7","significant after Holm in % of the halves: "+", ".join(f"{q} {e} {n}" for (q,e),n in hit.items()))
g=json.load(open(T+"growth_rule.json"))
for n in (10_000,30_000,100_000,300_000,1_000_000): m=math.ceil(10*n/2681468); say("Section 4.3",f"white-box, {n} passages: m = {m}, missed {st.mean(g[f'{n}|{s}'][m-1] for s in range(3)):.1f}%")
print("CHECK4_DONE")
