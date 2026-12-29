"""Third part of the independent check (see check_numbers.py): the numbers added on 2026-12-28 and 29, recomputed from the raw result lists with plain loops, no code shared with the analysis scripts. Each printed line names the place in the paper."""
import json, math, os, random, statistics as st
import numpy as np
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=ROOT+"/results/phaseT/"; V=ROOT+"/results/phaseV/"; S=ROOT+"/results/phaseS/"; PRODUCTS=("qdrant","weaviate","chroma","milvus","pgvector"); BUILDS=("dflt","dfltrep1","dfltrep2"); FULL=2681468; SAMPLE=300000
say=lambda where,text:print(f"{where:12s} {text}",flush=True); truth={}
def closest(emb,qset):
    if (emb,qset) not in truth: truth[emb,qset]=[[int(i) for i in r[:10]] for r in np.load(f"{T}exact_{emb}.npz")[qset+"_I"]]
    return truth[emb,qset]
def missed(lists,t): return [t[q][0] not in {int(i) for i in lists[q]} for q in range(len(t))]
def pct(flags): flags=list(flags); return 100*sum(flags)/len(flags)
column=lambda a:[float(x) for x in (a[:,0] if a.ndim==2 else a)]
def lowest(values,part): v=sorted(values); x=(len(v)-1)*part; k=int(x); return v[k]+(v[min(k+1,len(v)-1)]-v[k])*(x-k)
def sign(b,c): n=b+c; return 1.0 if n==0 else min(1.0,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)
# 1. thinning: exact binomial probabilities instead of random draws
p=SAMPLE/FULL
def fewer(n,k): return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(min(k,n+1)))      # P(Bin(n,p) < k)
for name,emb,qset,ranks in (("NQ","bge-small","nq",T+"top3000all_bge-small_nq.npy"),("MS MARCO","marco","marco",T+"top3000all_marco_marco.npy")):
    if not os.path.exists(ranks): say("Section 4.3",f"{name}: thinning needs {os.path.basename(ranks)} (run code/phase_t_top3000all.py first)"); continue
    top=np.load(ranks,mmap_mode="r"); res=[]; stops=[]
    for tag in ("v1","v5","v6"):
        f=f"{V}{emb}__pgvector__{tag}.npz"
        if not os.path.exists(f): continue
        L=np.load(f)[qset+"_D_I"]; blind=deep=0
        for q in range(len(L)):
            got={int(i) for i in L[q]}; ahead=next((r for r,i in enumerate(top[q]) if int(i) in got),3000)
            if ahead: blind+=1-(1-p)**ahead; deep+=1-fewer(ahead,10)
            if ahead>=10: stops.append(ahead+1)
        res.append((100*blind/len(L),100*deep/len(L)))
    say("Section 4.3",f"{name}: thinned to 300,000: complete misses {min(r[1] for r in res):.2f}% to {max(r[1] for r in res):.2f}%, blind spots {min(r[0] for r in res):.1f}% to {max(r[0] for r in res):.1f}%; complete misses stop at rank {st.median(stops)} (median)")
for s,q in (("rand300k","nq"),("pages300k","nq"),("marco300k_s0","marco"),("marco300k_s1","marco")):
    z=np.load(f"{V}x_pgvector__{s}.npz"); a=b=c=0; n=len(z[q+"_truth"])
    for r,l in zip(z[q+"_truth"],z[q+"_D_I"]): got={int(i) for i in l}; r=[int(i) for i in r]; a+=r[0] not in got; b+=r[0] not in got and r[1] not in got; c+=not got&set(r)
    say("Section 4.3",f"sample {s}: blind {100*a/n:.1f}%, two closest missed {100*b/n:.1f}%, complete misses {100*c/n:.2f}%")
# 2. recurrence against questions of the same difficulty (tenth closest passage equally similar, not failed in the first build)
old=np.load(S+"per_query.npz"); ex=np.load(S+"exact_top200.npz"); t0=[[int(i) for i in r[:10]] for r in ex["idx"]]; tenth=[float(x) for x in ex["sim"][:,9]]; order=sorted(range(len(t0)),key=lambda q:tenth[q]); defaults={}
for e in PRODUCTS:
    F=[missed(old[f"idx__{e}__{b}-efdef"],t0) for b in BUILDS]; defaults[e]=F; again=[]; same=[]
    for i in range(3):
        fine=[q for q in order if not F[i][q]]; vals=[tenth[q] for q in fine]
        for j in range(3):
            if i==j: continue
            hit=tot=0; m=[]
            for q in range(len(t0)):
                if not F[i][q]: continue
                tot+=1; hit+=F[j][q]; lo=0; hi=len(vals)
                while lo<hi: k=(lo+hi)//2; lo,hi=(k+1,hi) if vals[k]<tenth[q] else (lo,k)
                near=sorted(range(max(0,lo-10),min(len(vals),lo+10)),key=lambda k:abs(vals[k]-tenth[q]))[:10]; m.append(sum(F[j][fine[k]] for k in near)/len(near))
            again.append(100*hit/tot); same.append(100*st.mean(m))
    say("Section 4.2",f"{e}: {st.mean(again):.0f}% of the blind spots recur, {st.mean(same):.1f}% of equally hard questions fail ({st.mean(again)/st.mean(same):.1f} times)")
# 3. random loading order: one build per product
for e in PRODUCTS:
    f=f"{V}x_{e}__shuffled.npz"
    if not os.path.exists(f): say("Section 4.2",f"{e}: no run with random order"); continue
    z=np.load(f); X=missed(z["nq_D_I"],closest("bge-small","nq")); r=[100*sum(a and b for a,b in zip(o,X))/sum(o) for o in defaults[e]]; say("Section 4.2",f"{e}, random order: {pct(X):.1f}% blind spots; {st.mean(r):.0f}% of the old ones recur ({st.mean(r)/pct(X):.1f} times the share of any question)")
# 4. the guard with its threshold set on answerable questions only (five random halves)
for q in ("triviaqa","popqa"):
    keep=sorted(json.load(open(f"{ROOT}/data/qsets/{q}__bge-small_answerable.json"))); t=closest("bge-small",q)
    for e in PRODUCTS:
        z=next(np.load(f) for f in (f"{V}bge-small__{e}__{k}.npz" for k in ("v6","v5")) if os.path.exists(f) and q+"_EQ_I" in np.load(f).files); d=column(z[q+"_D_S"]); a,b,u=[missed(z[f"{q}_{k}_I"],t) for k in ("D","U512","EQ")]; out=[]
        for seed in range(5):
            half=random.Random(seed).sample(keep,len(keep)//2); cut=lowest([d[i] for i in half],.10); g={i:(b[i] if d[i]<=cut else a[i]) for i in keep}; x=sum(g[i] and not u[i] for i in keep); y=sum(u[i] and not g[i] for i in keep); out.append((pct(g.values()),x,y,sign(x,y)))
        say("Section 4.5",f"answerable, {q}, {e}: guard {st.mean(o[0] for o in out):.1f}%, uniform effort {pct(u[i] for i in keep):.1f}%; p {min(o[3] for o in out):.2g} to {max(o[3] for o in out):.2g}; {'uniform effort better' if out[0][1]>out[0][2] else 'guard better'}")
# 5. predictors: errors in the sample and with one product left out
m=json.load(open(S+"measures.json")); y=[c[1] for c in m["configurations"]]; fam=[c[0].split()[0] for c in m["configurations"]]; ratio=json.load(open(S+"round12b.json"))["nq"]["1 - similarity ratio @5"]["values"]
def errors(x):
    slope=lambda I:sum(x[i]*y[i] for i in I)/sum(x[i]**2 for i in I); A=range(len(y)); s=slope(A); one=math.sqrt(st.mean((y[i]-s*x[i])**2 for i in A)); left=math.sqrt(st.mean((y[i]-slope([j for j in A if fam[j]!=fam[i]])*x[i])**2 for i in A)); return one,left
for n,x in [(k,m["measures"][k]["values"]) for k in ("1 - average recall (ten)","1 - recall of the first five","recall below 0.2 (at most one of ten returned)","returned at most 3 of ten","closest lost")]+[("similarity ratio of the first five",ratio)]: say("Table 3",f"{n}: error {errors(x)[0]:.2f}, product left out {errors(x)[1]:.2f}")
rows=json.load(open(f"{ROOT}/data/qsets/nq.json")); H=[j for j,r in enumerate(rows) if r["a"]]; exact=np.load(T+"exact_bge-small.npz")["nq_S"]; far=0; k=0
for i,c in enumerate(m["configurations"]):      # the ratio again from the scores that the products returned, where all ten were stored
    w=c[0].split(); s=old[f"sims__{w[0]}__{w[2]}-efdef"] if w[1]=="default" else (np.load(f"{V}bge-small__{w[0]}__v1.npz")[f"nq_{w[2]}_S"] if w[1]=="v1" and w[2]!="G" else None)
    if s is None or s.ndim!=2: continue
    v=100*(1-st.mean(st.mean(sorted((float(a) for a in s[q]),reverse=True)[r]/float(exact[q][r]) for r in range(5)) for q in H)); far=max(far,abs(v-ratio[i])); k+=1
say("Table 3",f"similarity ratio from the returned scores, {k} configurations: largest difference {far:.3f} points")
# 6. other shares of repeats (Figure 3): blind spots that the guard leaves
c=json.load(open(S+"round12c.json")); worst=0
for emb,q in (("bge-small","nq"),("marco","marco"),("bge-small","triviaqa"),("bge-small","popqa")):
    for e in PRODUCTS:
        z=np.load(f"{V}{emb}__{e}__v1.npz"); d=column(z[q+"_D_S"]); use=z[q+"_cal"]; a,b=[missed(z[f"{q}_{k}_I"],closest(emb,q)) for k in ("D","U512")]; half=[d[i] for i in range(len(d)) if use[i]]
        for x,v in c[f"{q} {e}"].items(): cut=lowest(half,float(x)); worst=max(worst,abs(pct(b[i] if d[i]<=cut else a[i] for i in range(len(d)))-v["guard"]))
say("Figure 3",f"blind spots left by the guard, 20 cases, six shares: largest difference to the stored values {worst:.3f} points")
print("CHECK3_DONE")
