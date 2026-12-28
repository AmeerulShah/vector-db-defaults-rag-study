"""Extra numbers, from stored results only. -> results/phaseS/round8.json
1. more effort, worse best passage? every pair of searches (less effort, effort 512) of every build; 2. blind spots among the questions that the collection can answer; 3. other shares of repeated searches in pgvector against a uniform effort of about the same cost (load test of build v2; linear interpolation in the logarithm of the effort);
4. pgvector after loading in a random order; 5. one exact search against one search with effort 512 in pgvector, one client."""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; XT={k:np.load(f"{T}/exact_{k}.npz") for k in ("bge-small","marco","minilm")}; o={}; pc=lambda x:100*float(np.mean(x)); miss=lambda I,J:~(I==J[:,:1]).any(1); one=lambda s:np.array(s[:,0] if s.ndim==2 else s,float)
n=bad=0; files=0
for f in sorted(os.listdir(V)):
    if not f.endswith(".npz") or "pilot" in f or f.startswith("kw"): continue
    z=np.load(f"{V}/{f}"); files+=1
    for q in sorted({k.split("_")[0] for k in z.files if k.endswith("_U512_S")}):
        h=one(z[f"{q}_U512_S"])
        for k in ("D","EQ","MX","U128","U256"):
            if f"{q}_{k}_S" in z.files: s=one(z[f"{q}_{k}_S"]); n+=len(s); bad+=int((s>h+1e-6).sum())
o["more effort, worse best passage: pairs of searches, cases, result files"]=[n,bad,files]; print(o)
for q in ("triviaqa","popqa"):
    a=np.array(json.load(open(f"{B}/data/qsets/{q}__bge-small_answerable.json"))); J=XT["bge-small"][f"{q}_I"][:,:10]
    for e in E:
        p=next(x for x in (f"{V}/bge-small__{e}__{t}.npz" for t in ("v6","v5","v1")) if os.path.exists(x) and f"{q}_MX_I" in np.load(x).files); z=np.load(p); s=z[f"{q}_D_S"][:,0].astype(float); r=s<np.quantile(s[z[f"{q}_cal"]],.10); d,u,x=[miss(z[f"{q}_{k}_I"],J) for k in ("D","EQ","U512")]; g=np.where(r,x,d); o.setdefault("answerable",{}).setdefault(q,{"questions":len(a)})[e]={"default":pc(d[a]),"guard":pc(g[a]),"uniform":pc(u[a]),"512":pc(x[a]),"repeated %":pc(r[a])}; print(q,e,{k:round(v,1) for k,v in o["answerable"][q][e].items()})
L=json.load(open(f"{V}/load_bge-small__pgvector__v2.json"))["runs"]; ms={k:1000/L[f"16|{k}"]["per_second"] for k in ("D","G","U128","U256","U512")}; rep=(ms["G"]-ms["D"])/(L["16|G"]["repeated%"]/100); z=np.load(f"{V}/bge-small__pgvector__v1.npz"); le=np.log([40,128,256,512]); co=np.array([ms[k] for k in ("D","U128","U256","U512")])
for q in ("nq","triviaqa","popqa"):
    J=XT["bge-small"][f"{q}_I"][:,:10]; b=[miss(z[f"{q}_{k}_I"],J) for k in ("D","U128","U256","U512")]; y=[pc(v) for v in b]; s=z[f"{q}_D_S"][:,0].astype(float); c=z[f"{q}_cal"]
    for sh in (.10,.20,.40):
        f=s<np.quantile(s[c],sh); r={"repeated %":pc(f),"guard":pc(np.where(f,b[3],b[0]))}
        for nm,pr in (("measured",rep),("one search with effort 512",ms["U512"])): x=float(np.interp(ms["D"]+f.mean()*pr,co,le)); r[f"uniform, cost of a repeat: {nm}"]=float(np.interp(x,le,y)); r[f"effort, cost of a repeat: {nm}"]=float(np.exp(x))
        o.setdefault("other shares, pgvector",{}).setdefault(q,{})[str(int(100*sh))]=r; print(q,sh,{k:round(v,1) for k,v in r.items()})
z=np.load(f"{V}/x_pgvector__shuffled.npz"); J=XT["bge-small"]["nq_I"][:,:10]; o["pgvector, random order: blind %"]=pc(miss(z["nq_D_I"],J)); l=json.load(open(f"{V}/lat_bge-small__pgvector__v2.json")); o["pgvector, one client, median ms: exact, effort 512"]=[l["exact_ms"]["median"],float(np.mean([r["U512"]["p50"] for r in l["rounds"]]))]; print({k:o[k] for k in list(o)[-2:]}); json.dump(o,open(f"{S}/round8.json","w"),indent=1); print("ROUND8_DONE")
