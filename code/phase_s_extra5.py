"""Extra analyses from stored results: false blind spots through ties, incoming links of the closest passage, both directions of answer changes, share of the lost passages in blind spots, repeats across products on the other question sets, second efforts below 512, two closest passages in samples. -> results/phaseS/extra5.json"""
import itertools, json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; BD=("dflt","dfltrep1","dfltrep2"); out={}
P=np.load(f"{S}/per_query.npz"); X2=np.load(f"{S}/exact_top200.npz"); ei,es=X2["idx"],X2["sim"]; n=len(ei); XT={k:np.load(f"{T}/exact_{k}.npz") for k in ("bge-small","marco","minilm")}; Xb=XT["bge-small"]["nq_I"][:,:10]; pc=lambda x:round(100*float(np.mean(x)),2)
lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)]); lostm=lambda I,J:np.array([[int(x) not in s for x in b] for b,s in ((b,set(a.tolist())) for a,b in zip(I,J))])
# ties: the closest passage is missing by its id, but a passage with the same similarity is returned
o={}
for e in E:
    a=[]
    for b in BD: I=P[f"idx__{e}__{b}-efdef"]; s=P[f"sims__{e}__{b}-efdef"].max(1); l=lost(I,ei[:,:10]); a.append([l.mean(),(l&(s>=es[:,0]-1e-5)).mean()])
    o[e]=[round(100*float(x),3) for x in np.mean(a,0)]
out["blind spots by id %, of them with an equally similar passage returned %"]=o; print("ties",o); print("exact first and second equally similar: % of the questions",pc(es[:,0]-es[:,1]<1e-5))
# incoming links of the closest passage in the white-box index
g=np.load(f"{T}/graph_bge-small_M16_efc64_b0.npy",mmap_mode="r"); N_=len(g); deg=np.zeros(N_,np.int32)
for s in range(0,N_,200000): a=np.asarray(g[s:s+200000]).ravel(); np.add.at(deg,a[a>=0],1)
W=np.load(f"{T}/run_bge-small_M16_efc64_b0.npz")["nq_ef40_I"]; l=lost(W,Xb); z=np.array([len(set(a.tolist())&set(b.tolist()))==0 for a,b in zip(W,Xb)]); d=deg[Xb[:,0]]; o={k:{"n":int(m.sum()),"median":float(np.median(d[m])),"share with at most 3 incoming links %":pc(d[m]<=3),"at most 5 %":pc(d[m]<=5),"none %":pc(d[m]==0)} for k,m in (("blind spots",l),("complete misses",z),("other questions",~l))}; out["incoming links of the closest passage"]=o; print("links",json.dumps(o))
# both directions of change, share of lost passages that belong to blind spots, mean number lost
qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]; A0={m:json.load(open(f"{B}/results/nq/answers_{m}/exact__default__k10.json")) for m in M}; H=[q for q in range(n) if qid[q] in A0[M[0]]]; o={}
for e in E:
    r=[]; ls=[]
    for b in BD:
        L=lostm(P[f"idx__{e}__{b}-efdef"],ei[:,:10]); ls.append([L[L[:,0]].sum()/L.sum(),L[L[:,0]].sum(1).mean(),(L[:,0]&L[:,1]).mean()])
        for m in M: a=json.load(open(f"{B}/results/nq/answers_{m}/{e}__{b}-efdef__k10.json")); x=np.array([A0[m][qid[q]]["contains"] for q in H]); y=np.array([a[qid[q]]["contains"] for q in H]); r.append([(x&~y).mean(),(~x&y).mean()])
    o[e]={"right to wrong %, wrong to right %":[round(100*float(v),2) for v in np.mean(r,0)],"share of the lost passages in blind spots %":round(100*float(np.mean([a[0] for a in ls])),1),"passages lost per blind spot":round(float(np.mean([a[1] for a in ls])),2),"two closest lost %":round(100*float(np.mean([a[2] for a in ls])),2)}
out["changes"]=o; print("changes",json.dumps(o)); o={}
for v in ("rand300k","pages300k"): z_=np.load(f"{V}/x_pgvector__{v}.npz"); L=lostm(z_["nq_D_I"],z_["nq_truth"]); o[v]=[pc(L[:,0]),pc(L[:,0]&L[:,1]),pc(L.all(1)),round(float(L[L[:,0]].sum(1).mean()),2)]
out["samples: closest, two closest, all ten lost %, passages lost per blind spot"]=o; print("samples",o)
# blind spots shared between products on the other question sets
o={}
for em,qn in (("bge-small","triviaqa"),("bge-small","popqa"),("marco","marco")):
    J=XT[em][f"{qn}_I"][:,:10]; b={e:lost(np.load(f"{V}/{em}__{e}__v1.npz")[f"{qn}_D_I"],J) for e in E if os.path.exists(f"{V}/{em}__{e}__v1.npz")}; o[f"{em}|{qn}"]={a:{c:round(100*float((b[a]&b[c]).sum()/b[a].sum())) for c in b if c!=a}|{"base":pc(b[a])} for a in b}
out["shared"]=o; [print("shared",k,json.dumps(v)) for k,v in o.items()]
# second effort 128 or 256 instead of 512, for a larger share at the same cost (fourth build, NQ; costs from the load tests)
o={}
for e in E:
    z_=np.load(f"{V}/bge-small__{e}__v1.npz"); LD=json.load(open([p for p in (f"{V}/load_bge-small__{e}__v2.json",f"{V}/load_bge-small__{e}__v1.json") if os.path.exists(p)][0]))["runs"]; r={m:LD[f"16|{m}"]["per_second"] for m in ("D","G","U128","U256","U512")}; q3=json.load(open(f"{V}/bge-small__{e}__v3.json"))["used"]; u=q3["per_second"]; rep=(u["default"]/u["guard"]-1)/(q3["repeated%"]/100); k=rep/(u["default"]/u["effort 512"]); c={"U128":k*r["D"]/r["U128"],"U256":k*r["D"]/r["U256"],"U512":rep}; s=z_["nq_D_S"][:,0]; cal=z_["nq_cal"]; bD=lost(z_["nq_D_I"],Xb); w={}
    for m in ("U128","U256","U512"): sh=min(1.0,.10*rep/c[m]); F=s<=np.quantile(s[cal],sh); w[m]=[round(100*sh,1),pc(np.where(F,lost(z_[f"nq_{m}_I"],Xb),bD))]
    o[e]=w; print("second effort: share repeated at the cost of 10% with 512, blind spots left",e,w)
out["second effort"]=o; json.dump(out,open(f"{S}/extra5.json","w"),indent=1); print("EXTRA5_DONE")
