"""Extra analyses, from stored results only (numpy). -> results/phaseS/rev3.json
same_wrong: when a question fails in two products, how many of the wrong passages of the first are also returned by the second.
closed: links inside the list of 40 passages at the end of a search in the white-box index, by outcome (walk over the ranks of the 3,000 closest passages, start = the ten passages of a search with effort 10).
nograph: predictors of failures that need no graph (similarity of the exact first passage, drop from the 10th to the 100th, gap first to tenth), next to the pocket size.
replaced: rank in the whole collection of the wrong passages that a failed search returns, graph index against cluster index.
growth_ci: complete misses in the full collection against the two samples of 300,000 passages (pgvector), bootstrap over questions.
abstain: search again when the model says that the passages do not contain the answer, against the guard (fourth build).
failed_score: best returned score of failed questions against the best score that exact search finds for them."""
import heapq, itertools, json, os, re
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"
Z=np.load(f"{S}/per_query.npz"); X2=np.load(f"{S}/exact_top200.npz"); ei,es=X2["idx"][:,:10],X2["sim"]; n=len(ei); E=["qdrant","weaviate","chroma","pgvector","milvus"]; BD=("dflt","dfltrep1","dfltrep2"); out={}
hit=lambda I,J=ei:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,J)])
L={(e,b):Z[f"idx__{e}__{b}-efdef"] for e in E for b in BD}; W=[np.load(f"{T}/run_bge-small_M16_efc64_b{i}.npz")["nq_ef40_I"] for i in range(3)]; Xb=np.load(f"{T}/exact_bge-small.npz")["nq_I"][:,:10]
for i in range(3): L[("white-box",("dflt","dfltrep1","dfltrep2")[i])]=W[i]
h={k:hit(v,Xb if k[0]=="white-box" else ei) for k,v in L.items()}
# ---- same wrong passages
def same(a,b):
    v=[]; fa,fb=h[a]<=5,h[b]<=5
    for q in np.where(fa&fb)[0]:
        r=set(ei[q].tolist()); wa=[x for x in L[a][q].tolist() if x>=0 and x not in r]
        if wa: v.append(len(set(wa)&set(L[b][q].tolist()))/len(wa))
    return v
P=E+["white-box"]; out["same_wrong"]={}
for a in P:
    out["same_wrong"][a]={}
    for b in P:
        v=[]
        for x,y in (itertools.permutations(BD,2) if a==b else itertools.product(BD,BD)): v+=same((a,x),(b,y))
        out["same_wrong"][a][b]=[round(100*float(np.mean(v)),1) if v else None,len(v)]
print("same wrong passages, % (row fails and returns them, column fails too)"); [print("  ",a,out["same_wrong"][a]) for a in P]
# ---- closed list at the end of the search
TI=np.load(f"{T}/top3000all_bge-small_nq.npy",mmap_mode="r"); K=TI.shape[1]; out["closed"]={}; agg={}
rank=np.full(2681468,99999,np.int32)
for b in range(3):
    g=np.load(f"{T}/graph_bge-small_M16_efc64_b{b}.npy",mmap_mode="r"); I0=np.load(f"{T}/run_bge-small_M16_efc64_b{b}.npz")["nq_ef10_I"]; hb=h[("white-box",BD[b])]; rng=np.random.default_rng(b); qs=np.concatenate([np.where(hb<=5)[0],rng.choice(np.where(hb==10)[0],400,replace=False)])
    for q in qs:
        ids=np.asarray(TI[q]); rank[ids]=np.arange(1,K+1); st=sorted({int(rank[i]) for i in I0[q] if i>=0 and rank[i]<=K}); lst=list(st); seen=set(st); done=set()
        while True:
            c=[r for r in lst if r not in done]
            if not c: break
            r=c[0]; done.add(r)
            for u in np.asarray(g[ids[r-1]]).tolist():
                if u>=0:
                    k=int(rank[u])
                    if k<=K and k not in seen: seen.add(k); lst.append(k)
            lst=sorted(lst)[:40]
        s=set(lst); inn=tot=0
        for r in lst:
            nb=[u for u in np.asarray(g[ids[r-1]]).tolist() if u>=0]; tot+=len(nb); inn+=sum(int(rank[u]) in s for u in nb)
        got=sum(r<=10 for r in lst); key="complete miss" if hb[q]==0 else ("partial miss" if hb[q]<=5 else "all ten returned"); agg.setdefault(key,[]).append((inn/max(1,tot),got,len(lst),float(np.median(lst))))
        rank[ids]=99999
for k,v in agg.items(): a=np.array(v); out["closed"][k]={"n":len(a),"links that stay inside the list, %":round(100*float(a[:,0].mean()),1),"right passages in the list (walk)":round(float(a[:,1].mean()),2),"list length":round(float(a[:,2].mean()),1),"median rank of the listed passages":round(float(np.median(a[:,3])),1)}
print("closed",json.dumps(out["closed"]))
# ---- predictors without a graph
def auc(p,q): a=np.concatenate([p,q]).astype(float); u,i,c=np.unique(a,return_inverse=True,return_counts=True); r=(np.cumsum(c)-(c-1)/2)[i]; return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(q)))
p6=[np.load(f"{T}/pockets_all_b{b}.npz")["P6"] for b in range(3)]; pr={"exact first score (low)":-es[:,0],"exact tenth score (low)":-es[:,9],"drop from 10th to 100th (small)":-(es[:,9]-es[:,99]),"drop from 10th to 200th (small)":-(es[:,9]-es[:,199]),"gap first to tenth (small)":-(es[:,0]-es[:,9])}; out["nograph"]={}
for e in E+["white-box"]:
    o={}
    for nm,x in pr.items(): o[nm]=round(float(np.mean([auc(x[h[(e,b)]<=5],x[h[(e,b)]>5]) for b in BD])),3)
    o["pocket size (mean of three measuring indexes)"]=round(float(np.mean([auc(p[h[(e,b)]<=5],p[h[(e,b)]>5]) for bi,b in enumerate(BD) for pi,p in enumerate(p6) if e!="white-box" or pi!=bi])),3); o["right passages lost in the measured index"]=round(float(np.mean([auc(10-h[("white-box",BD[pi])][h[(e,b)]<=5],10-h[("white-box",BD[pi])][h[(e,b)]>5]) for bi,b in enumerate(BD) for pi in range(3) if e!="white-box" or pi!=bi])),3); out["nograph"][e]=o
print("nograph"); [print("  ",k,v) for k,v in out["nograph"].items()]
# ---- what comes back instead
iv=np.load(f"{T}/ivf_bge-small_L1638_b0.npz")["nq_p24_I"]; o={}
for nm,I in (("graph (white-box)",W[0]),("cluster",iv),("pgvector",L[("pgvector","dflt")]),("milvus",L[("milvus","dflt")]),("chroma",L[("chroma","dflt")])):
    hh=hit(I,Xb if nm[0] in "gc" and nm!="chroma" else ei); r1=[]; best=[]
    for q in np.where(hh<=5)[0]:
        d={int(x):k+1 for k,x in enumerate(np.asarray(TI[q]).tolist())}; w=[d.get(int(x),3001) for x in I[q].tolist() if x>=0]; w=[x for x in w if x>10]; r1+=w; best.append(min(w) if w else 0)
    o[nm]={"failures":int((hh<=5).sum()),"wrong passages":len(r1),"median rank":float(np.median(r1)),"p75, p90":[float(x) for x in np.percentile(r1,[75,90])],"outside the 3,000 closest %":round(100*float(np.mean(np.array(r1)>3000)),1),"within the 20 closest %":round(100*float(np.mean(np.array(r1)<=20)),1)}
out["replaced"]=o; print("replaced"); [print("  ",k,v) for k,v in o.items()]
# ---- growth
z1,z2=np.load(f"{V}/x_pgvector__rand300k.npz"),np.load(f"{V}/x_pgvector__pages300k.npz"); m0=lambda z:(hit(z["nq_D_I"],z["nq_truth"])==0).astype(float); a,b=m0(z1),m0(z2); f=np.mean([h[("pgvector",x)]==0 for x in BD],0); bt=np.random.default_rng(7).integers(0,n,(10000,n)); num=f[bt].mean(1); den=((a+b)/2)[bt].mean(1); out["growth_ci"]={"n complete misses in the samples":[int(a.sum()),int(b.sum())],"full %":100*float(f.mean()),"ratio":float(f.mean()/((a+b)/2).mean()),"95% interval":[float(x) for x in np.percentile(num/den,[2.5,97.5])],"ratios per sample":[float(f.mean()/a.mean()),float(f.mean()/b.mean())]}; fa=[100*float((hit(z["nq_D_I"],z["nq_truth"])<=5).mean()) for z in (z1,z2)]; out["growth_ci"]["failures % in the samples"]=fa; out["growth_ci"]["failures % full"]=100*float(np.mean([h[("pgvector",x)]<=5 for x in BD])); print("growth",out["growth_ci"])
# ---- best score of failed searches against what exact search finds
o={}
for e in E:
    sc=[Z[f"sims__{e}__{b}-efdef"].max(1) for b in BD]; o[e]={"failed: returned, exact":[round(float(np.median(np.concatenate([sc[i][h[(e,b)]<=5] for i,b in enumerate(BD)]))),3),round(float(np.median(np.concatenate([es[:,0][h[(e,b)]<=5] for b in BD]))),3)],"complete misses: returned, exact":[round(float(np.median(np.concatenate([sc[i][h[(e,b)]==0] for i,b in enumerate(BD)]))),3),round(float(np.median(np.concatenate([es[:,0][h[(e,b)]==0] for b in BD]))),3)],"all ten returned":round(float(np.median(np.concatenate([sc[i][h[(e,b)]==10] for i,b in enumerate(BD)]))),3)}
out["failed_score"]=o; print("failed_score",o)
# ---- the model as the detector
AB=re.compile(r"\b(not (mentioned|specified|provided|stated|found|applicable|given|listed|in the passages|available|known|clear|explicitly|described|discussed|answered|included|sure|directly|enough|present|possible|identified|named|addressed|referenced|detailed|covered)|no (information|mention|answer|relevant|specific|details|data)|unknown|none|n/?a|cannot|can't|does not|do not|doesn't|don't|isn't|is not|unclear|unable|insufficient|there is no|no passages?|not answerable)\b",re.I); o={}
for e in E:
    ms=[m for m in ("qwen25-3b","qwen25-7b","llama32-3b","phi4-mini") if all(os.path.exists(f"{V}/answers_{m}/bge-small__nq__v1__{x}.json") for x in ("exact",f"{e}_D",f"{e}_U512"))]
    if not ms: continue
    r=[]
    for m in ms:
        x0,d,u=[json.load(open(f"{V}/answers_{m}/bge-small__nq__v1__{x}.json")) for x in ("exact",f"{e}_D",f"{e}_U512")]; ks=sorted(map(int,x0)); fl=np.array([bool(AB.search(d[str(k)]["a"]) or not d[str(k)]["a"].strip()) for k in ks]); A=lambda y:np.array([y[str(k)]["ok"] for k in ks],float); r.append((100*fl.mean(),100*(A(x0)-A(d)).mean(),100*(A(x0)-np.where(fl,A(u),A(d))).mean()))
    a=np.mean(r,0); o[e]={"models":ms,"repeated %":float(a[0]),"answer loss default":float(a[1]),"answer loss after repeating when the model abstains":float(a[2])}
out["abstain"]=o; print("abstain",json.dumps(o)); json.dump(out,open(f"{S}/rev3.json","w"),indent=1); print("REV3_DONE")
