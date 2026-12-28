"""Extra numbers, from stored results only. -> results/phaseS/round10.json
1. Blind spots that return after a rebuild from the same data, for every embedding model, collection and question set with two or more default builds of a product (mean over ordered pairs of builds), and in the white-box index.
2. White-box index: list length needed in one build for the questions that are blind spots in ANOTHER build, and for those that are not (no longer true by definition).
3. Complete misses that the test exposes, and complete misses at default settings on every question set.
4. Closed-book control and the runs with changed passages: 95% intervals over questions.
5. Samples and full collection of MS MARCO, white-box index and pgvector (if measured)."""
import glob, json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; XT={k:np.load(f"{T}/exact_{k}.npz") for k in ("bge-small","marco","minilm")}; o={}; pc=lambda x:100*float(np.mean(x)); miss=lambda I,J:~(I==J[:,:1]).any(1); allm=lambda I,J:~(I[:,:,None]==J[:,None,:10]).any((1,2)); one=lambda s:np.array(s[:,0] if s.ndim==2 else s,float)
SETS=[("bge-small","nq"),("bge-small","triviaqa"),("bge-small","popqa"),("marco","marco"),("minilm","nq"),("minilm","triviaqa"),("minilm","popqa")]
def builds(em,q,e):
    r={}
    for f in sorted(glob.glob(f"{V}/{em}__{e}__v[0-9].npz"))+[f"{V}/rates_{em}__{e}__lists.npz"]:
        if os.path.exists(f):
            z=np.load(f)
            if f"{q}_D_I" in z.files: r[os.path.basename(f)[:-4].split("__")[-1]]=z[f"{q}_D_I"]
    return r
rng=np.random.default_rng(7)
def back(M_):      # M_: builds x questions, blind or not
    n=M_.shape[1]; W=np.stack([np.bincount(b,minlength=n) for b in rng.integers(0,n,(4000,n))]).astype(float); P=[(i,j) for i in range(len(M_)) for j in range(len(M_)) if i!=j]
    a=[(M_[i]&M_[j]) for i,j in P]; b=[M_[i] for i,j in P]; c=[(~M_[i]&M_[j]) for i,j in P]; d=[~M_[i] for i,j in P]; f=lambda w:(np.mean([(w@x)/np.maximum(w@y,1) for x,y in zip(a,b)],0),np.mean([(w@x)/np.maximum(w@y,1) for x,y in zip(c,d)],0)); r,s=f(np.ones(n)); br,_=f(W); return {"builds":len(M_),"blind %":100*float(M_.mean()),"return %":100*float(r),"95%":[100*float(x) for x in np.percentile(br,[2.5,97.5])],"others %":100*float(s),"blind spots per build":float(M_.sum(1).mean())}
for em,q in SETS:
    J=XT[em][f"{q}_I"][:,:10]
    for e in E:
        b=builds(em,q,e)
        if len(b)>1:
            k=list(b); same=[(x,y) for i,x in enumerate(k) for y in k[i+1:] if (b[x]==b[y]).all(1).mean()>.999]; r=back(np.stack([miss(I,J) for I in b.values()])); r["names"]=k; r["identical lists"]=same; o.setdefault("return after a rebuild",{}).setdefault(f"{em}|{q}",{})[e]=r; print(em,q,e,{a:(round(v,1) if isinstance(v,float) else v) for a,v in r.items()})
    fs=[f"{T}/run_{em}_M16_efc64_b{i}.npz" for i in range(3)]
    if all(os.path.exists(f) for f in fs) and f"{q}_ef40_I" in np.load(fs[0]).files: r=back(np.stack([miss(np.load(f)[f"{q}_ef40_I"],J) for f in fs])); o["return after a rebuild"].setdefault(f"{em}|{q}",{})["white-box"]=r; print(em,q,"white-box",{a:(round(v,1) if isinstance(v,float) else v) for a,v in r.items()})
def auc(p,n): v=np.concatenate([p,n]).astype(float); u,i,c=np.unique(v,return_inverse=True,return_counts=True); rk=(np.cumsum(c)-(c-1)/2)[i]; return float((rk[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)))
for em,q in SETS:
    fs=[f"{T}/pockets_closest_b{i}_{em}_{q}.npz" for i in range(3)]
    if not all(os.path.exists(f) for f in fs): continue
    J=XT[em][f"{q}_I"][:,:10]; PC=[np.load(f)["PC"] for f in fs]; ms=[miss(np.load(f"{T}/run_{em}_M16_efc64_b{i}.npz")[f"{q}_ef40_I"],J) for i in range(3)]; P=[(i,j) for i in range(3) for j in range(3) if i!=j]
    r={"blind in the other build: median":float(np.mean([np.median(PC[i][ms[j]]) for i,j in P])),"quartiles":[float(np.mean([np.percentile(PC[i][ms[j]],x) for i,j in P])) for x in (25,75)],"not blind in the other build: median":float(np.mean([np.median(PC[i][~ms[j]]) for i,j in P])),"needs more than 40, blind / others %":[float(np.mean([pc(PC[i][ms[j]]>40) for i,j in P])),float(np.mean([pc(PC[i][~ms[j]]>40) for i,j in P]))],"needs more than 10, blind / others %":[float(np.mean([pc(PC[i][ms[j]]>10) for i,j in P])),float(np.mean([pc(PC[i][~ms[j]]>10) for i,j in P]))],"auc":float(np.mean([auc(PC[i][ms[j]],PC[i][~ms[j]]) for i,j in P])),"same build: medians":[float(np.mean([np.median(PC[i][ms[i]]) for i in range(3)])),float(np.mean([np.median(PC[i][~ms[i]]) for i in range(3)]))]}; o.setdefault("list needed, build A by failures in build B",{})[f"{em}|{q}"]=r; print("LIST",em,q,json.dumps(r))
for em,q in SETS:
    J=XT[em][f"{q}_I"][:,:10]
    for e in E:
        for t in ("v6","v5","v1"):
            f=f"{V}/{em}__{e}__{t}.npz"
            if not os.path.exists(f): continue
            z=np.load(f)
            if f"{q}_U512_S" not in z.files: continue
            D,H=one(z[f"{q}_D_S"]),one(z[f"{q}_U512_S"]); bl=miss(z[f"{q}_D_I"],J); am=allm(z[f"{q}_D_I"],J); ex=H>D+1e-6; o.setdefault("complete misses",{}).setdefault(f"{em}|{q}",{}).setdefault(e,{})[t]={"complete misses %":pc(am),"n":int(am.sum()),"exposed, complete misses %":pc(ex[am]) if am.any() else None,"exposed, blind spots %":pc(ex[bl]),"exposed, other blind spots %":pc(ex[bl&~am]) if (bl&~am).any() else None}
for k,v in o["complete misses"].items(): print(k,{e:{t:[round(x,1) if x is not None else None for x in (r["complete misses %"],r["n"],r["exposed, complete misses %"],r["exposed, blind spots %"])] for t,r in w.items()} for e,w in v.items()})
M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; rows=json.load(open(f"{B}/data/qsets/nq.json")); I=np.load(f"{V}/bge-small__pgvector__v1.npz")["nq_D_I"]; bl=miss(I,XT["bge-small"]["nq_I"][:,:10]); Kq=[j for j,r in enumerate(rows) if r["a"] and bl[j]]; W=np.stack([np.bincount(x,minlength=len(Kq)) for x in rng.integers(0,len(Kq),(10000,len(Kq)))]).astype(float)/len(Kq); A={k:np.mean([(lambda d:[bool(d[str(j)]["ok"]) for j in Kq])(json.load(open(f"{V}/answers_{m}/bge-small__nq__v1__{k}.json"))) for m in M],0) for k in ("exact","nc","pgvector_CF","pgvector_D","closed")}; iv=lambda v:[100*float(v.mean())]+[100*float(x) for x in np.percentile(W@v,[2.5,97.5])]
o["changed passages, pgvector's blind spots"]={"n":len(Kq),"correct %":{k:iv(v) for k,v in A.items()},"exact - without the closest":iv(A["exact"]-A["nc"]),"without the closest - next best":iv(A["nc"]-A["pgvector_CF"]),"no passages - pgvector":iv(A["closed"]-A["pgvector_D"]),"next best - pgvector":iv(A["pgvector_CF"]-A["pgvector_D"])}; print(json.dumps(o["changed passages, pgvector's blind spots"]))
c4=[(v[e]["v1"]["n"],v[e]["v1"]["n"]*(v[e]["v1"]["exposed, complete misses %"] or 0)/100) for k,v in o["complete misses"].items() if not k.startswith("minilm") for e in E]; o["complete misses exposed, first build, four question sets: n, exposed"]=[sum(x[0] for x in c4),round(sum(x[1] for x in c4))]; print(o["complete misses exposed, first build, four question sets: n, exposed"])
J=XT["bge-small"]["nq_I"][:,:10]; dp=[]
for i in range(3): z=np.load(f"{T}/run_bge-small_M16_efc64_b{i}.npz"); b0=miss(z["nq_ef40_I"],J); dp.append([pc(miss(z[f"nq_ef{x}_I"],J)[b0]) for x in (64,128,256,512,1024,2048)])
o["white-box index: blind spots with effort 40 that are still lost with effort 64, 128, 256, 512, 1024, 2048, %"]=[float(x) for x in np.mean(dp,0)]; print("STILL LOST",np.round(np.mean(dp,0),1).tolist())
bs=[]      # guard and uniform effort on the questions that the collection can answer
for q in ("triviaqa","popqa"):
    J=XT["bge-small"][f"{q}_I"][:,:10]; a=np.array(json.load(open(f"{B}/data/qsets/{q}__bge-small_answerable.json")))
    for e in E: z=np.load(next(x for x in (f"{V}/bge-small__{e}__{t}.npz" for t in ("v6","v5")) if os.path.exists(x) and f"{q}_EQ_I" in np.load(x).files)); s=one(z[f"{q}_D_S"]); r=s<np.quantile(s[z[f"{q}_cal"]],.10); d,u,x=[miss(z[f"{q}_{k}_I"],J) for k in ("D","EQ","U512")]; bs.append([q,e,len(a),pc(np.where(r,x,d)[a]),pc(u[a])])
o["answerable questions: set, product, questions, guard %, uniform effort %"]=bs; print("ANSWERABLE",[[b[0],b[1],round(b[3],1),round(b[4],1)] for b in bs])
g=lambda f:json.load(open(f)) if os.path.exists(f) else None
if g(f"{T}/growth_marco.json"):
    G=g(f"{T}/growth_marco.json"); r={}
    for k,v in G.items(): r.setdefault(k.split("|")[0],[]).append([v["closest lost %"],v["complete miss %"],v["recall"]])
    J=XT["marco"]["marco_I"][:,:10]; r["full"]=[(lambda I:[pc(miss(I,J)),pc(allm(I,J)),float((I[:,:,None]==J[:,None,:]).any(2).sum(1).mean()/10)])(np.load(f"{T}/run_marco_M16_efc64_b{i}.npz")["marco_ef40_I"]) for i in range(3)]; o["growth, MS MARCO, white-box: blind, complete misses, recall"]=r; print("GROWTH",{k:np.round(np.mean(v,0),3).tolist() for k,v in r.items()})
xs=[f for f in (f"{V}/x_pgvector__marco300k_s{i}.npz" for i in (0,1)) if os.path.exists(f)]
if xs:
    r=[]; 
    for f in xs: z=np.load(f); I,J=z["marco_D_I"],z["marco_truth"][:,:10]; r.append([pc(miss(I,J)),pc(allm(I,J)),float((I[:,:,None]==J[:,None,:]).any(2).sum(1).mean()/10)])
    J=XT["marco"]["marco_I"][:,:10]; fu=[(lambda I:[pc(miss(I,J)),pc(allm(I,J)),float((I[:,:,None]==J[:,None,:]).any(2).sum(1).mean()/10)])(I) for I in builds("marco","marco","pgvector").values()]; a=np.stack([allm(np.load(f)["marco_D_I"],np.load(f)["marco_truth"][:,:10]) for f in xs]).mean(0); b=np.stack([allm(I,J) for I in builds("marco","marco","pgvector").values()]).mean(0); n=len(a); W=np.stack([np.bincount(x,minlength=n) for x in rng.integers(0,n,(4000,n))]).astype(float); q_=(W@b)/np.maximum(W@a,1e-9); o["samples, MS MARCO, pgvector"]={"samples: blind, complete misses, recall":r,"full collection, by build":fu,"complete misses, full / samples":[float(b.sum()/a.sum())]+[float(x) for x in np.percentile(q_,[2.5,97.5])]}; print("PG SAMPLES",json.dumps(o["samples, MS MARCO, pgvector"]))
json.dump(o,open(f"{S}/round10.json","w"),indent=1); print("ROUND10_DONE")
