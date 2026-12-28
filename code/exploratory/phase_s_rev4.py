"""Extra analyses, from stored results only (numpy). The measure "closest passage lost" next to "failure" (at most five of the ten) in every research question; variation between builds; chance level for the shared wrong passages; steps of the rule that sets the share. -> results/phaseS/rev4.json"""
import itertools, json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; BD=("dflt","dfltrep1","dfltrep2"); MOD=("qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"); out={}
Z=np.load(f"{S}/per_query.npz"); X2=np.load(f"{S}/exact_top200.npz"); ei,es=X2["idx"][:,:10],X2["sim"]; n=len(ei); XT=np.load(f"{T}/exact_bge-small.npz"); Xb=XT["nq_I"][:,:10]; ids=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]
hit=lambda I,J:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,J)]); first=lambda I,J:np.array([b[0] not in a for a,b in zip(I,J)])
L={(e,b):Z[f"idx__{e}__{b}-efdef"] for e in E for b in BD}; TR={k:ei for k in L}
for i in range(3): L[("white-box",BD[i])]=np.load(f"{T}/run_bge-small_M16_efc64_b{i}.npz")["nq_ef40_I"]; TR[("white-box",BD[i])]=Xb
h={k:hit(v,TR[k]) for k,v in L.items()}; c={k:first(v,TR[k]) for k,v in L.items()}; P=E+["white-box"]; r1=lambda x:round(float(x),1); r2=lambda x:round(float(x),2)
bt=np.random.default_rng(7).integers(0,n,(10000,n))
# ---- A measures per product, range over the three builds, answer loss by group
an=np.array([k for k,q in enumerate(ids) if q in json.load(open(f"{B}/results/nq/answers_{MOD[0]}/exact__default__k10.json"))]); ANS=lambda m,run:(lambda d:np.array([bool(d[ids[k]]["contains"]) for k in an],float))(json.load(open(f"{B}/results/nq/answers_{m}/{run}__k10.json"))); EXA={m:ANS(m,"exact__default") for m in MOD}; ba=np.random.default_rng(8).integers(0,len(an),(10000,len(an))); D={}
print("answers",len(an)); out["A"]={}
for e in E:
    D[e]=np.array([np.mean([EXA[m]-ANS(m,f"{e}__{b}-efdef") for m in MOD],0) for b in BD]); d=D[e]; C=np.array([c[(e,b)] for b in BD]); F=np.array([h[(e,b)]<=5 for b in BD]); H0=np.array([h[(e,b)]==0 for b in BD]); o={}
    for nm,M_ in (("closest lost",C),("failure",F),("complete miss",H0)):
        w=(d*M_[:,an]).sum(0); t=d.sum(0); ci=np.percentile(100*w[ba].sum(1)/t[ba].sum(1),[2.5,97.5]); o[nm]={"%":r2(100*M_.mean()),"by build %":[r2(100*x.mean()) for x in M_],"% of the questions with answers":r2(100*M_[:,an].mean()),"share of the loss %":r1(100*w.sum()/t.sum()),"95% interval":[r1(x) for x in ci],"loss per question":r1(100*(d*M_[:,an]).sum()/M_[:,an].sum())}
    o["loss, points"]=r2(100*d.mean()); o["loss by build"]=[r2(100*x.mean()) for x in d]; o["loss per question that keeps the closest"]=r2(100*(d*~C[:,an]).sum()/(~C[:,an]).sum()); o["recall by build"]=[round(float(h[(e,b)].mean()/10),3) for b in BD]; o["failure and closest kept, loss per question"]=r1(100*(d*(F&~C)[:,an]).sum()/max(1,(F&~C)[:,an].sum())); o["failure and closest kept, %"]=r2(100*(F&~C).mean()); out["A"][e]=o; print(e,json.dumps(o))
# accuracy when the closest is lost, and in failures, exact -> default
for e in E:
    for nm,M_ in (("closest lost",lambda b:c[(e,b)]),("failure",lambda b:h[(e,b)]<=5)):
        a=[];z=[]
        for b in BD:
            s=M_(b)[an]
            for m in MOD: a.append(EXA[m][s].sum()/max(1,s.sum())); z.append(ANS(m,f"{e}__{b}-efdef")[s].sum()/max(1,s.sum()))
        out["A"][e][nm]["exact -> default, % correct"]=[r1(100*np.mean(a)),r1(100*np.mean(z))]
    print(e,"closest lost",out["A"][e]["closest lost"]["exact -> default, % correct"],"failure",out["A"][e]["failure"]["exact -> default, % correct"])
# ---- B repeat after a rebuild and across products
out["B"]={}
for nm,W in (("closest lost",c),("failure",{k:v<=5 for k,v in h.items()})):
    M_={}
    for a in P:
        M_[a]={}
        for b in P:
            v=[(W[(a,x)]&W[(b,y)]).sum()/W[(a,x)].sum() for x,y in (itertools.permutations(BD,2) if a==b else itertools.product(BD,BD))]; M_[a][b]=r1(100*np.mean(v))
    base={a:r2(100*np.mean([W[(a,x)].mean() for x in BD])) for a in P}; ci={}
    for a in E:
        num=np.sum([(W[(a,x)]&W[(a,y)]).astype(float) for x,y in itertools.permutations(BD,2)],0); den=np.sum([W[(a,x)].astype(float)*2 for x in BD],0); ci[a]=[r1(x) for x in np.percentile(100*num[bt].sum(1)/den[bt].sum(1),[2.5,97.5])]
    out["B"][nm]={"matrix":M_,"base":base,"interval of the diagonal":ci}; print("B",nm); [print("  ",a,M_[a],"base",base[a],"ci",ci.get(a)) for a in P]
# ---- C graph against cluster index
iv=np.load(f"{T}/ivf_bge-small_L1638_b0.npz")["nq_p24_I"]; W0=L[("white-box","dflt")]; out["C"]={k:{"recall":round(float(hit(I,Xb).mean()/10),3),"closest lost %":r2(100*first(I,Xb).mean()),"first five all lost %":r2(100*np.mean([not (set(b[:5].tolist())&set(a.tolist())) for a,b in zip(I,Xb)])),"of the questions that lose the closest: also lose the second, all of the first five %":(lambda s:[r1(100*np.mean([b[1] not in a for a,b in zip(I[s],Xb[s])])),r1(100*np.mean([not (set(b[:5].tolist())&set(a.tolist())) for a,b in zip(I[s],Xb[s])]))])(first(I,Xb))} for k,I in (("graph",W0),("cluster",iv))}; print("C",out["C"])
for e in E: s=c[(e,"dflt")]; I=L[(e,"dflt")]; out["C"][e]={"of the questions that lose the closest: also lose the second, all of the first five %":[r1(100*np.mean([b[1] not in a for a,b in zip(I[s],ei[s])])),r1(100*np.mean([not (set(b[:5].tolist())&set(a.tolist())) for a,b in zip(I[s],ei[s])]))],"mean number of the ten lost when the closest is lost":r1(10-h[(e,"dflt")][s].mean())}; print("  ",e,out["C"][e])
# ---- D growth in pgvector
o={"full":[r2(100*np.mean([c[("pgvector",b)].mean() for b in BD])),r2(100*np.mean([(h[("pgvector",b)]<=5).mean() for b in BD])),r2(100*np.mean([(h[("pgvector",b)]==0).mean() for b in BD]))]}
for v in ("rand300k","pages300k"): z=np.load(f"{V}/x_pgvector__{v}.npz"); o[v]=[r2(100*first(z["nq_D_I"],z["nq_truth"]).mean()),r2(100*(hit(z["nq_D_I"],z["nq_truth"])<=5).mean()),r2(100*(hit(z["nq_D_I"],z["nq_truth"])==0).mean())]
f=np.mean([c[("pgvector",b)] for b in BD],0).astype(float); s2=[first(np.load(f"{V}/x_pgvector__{v}.npz")["nq_D_I"],np.load(f"{V}/x_pgvector__{v}.npz")["nq_truth"]).astype(float) for v in ("rand300k","pages300k")]; q=f[bt].mean(1)/(sum(s2)/2)[bt].mean(1); o["ratio closest lost full / samples [95%]"]=[r2(f.mean()/((s2[0]+s2[1])/2).mean())]+[r2(x) for x in np.percentile(q,[2.5,97.5])]; out["D"]=o; print("D closest lost, failure, complete miss %",o)
# ---- E, F signals
def auc(p,q): a=np.concatenate([p,q]).astype(float); u,i,k=np.unique(a,return_inverse=True,return_counts=True); r=(np.cumsum(k)-(k-1)/2)[i]; return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(q)))
p6=[np.load(f"{T}/pockets_all_b{b}.npz")["P6"] for b in range(3)]; out["F"]={}
for e in E+["white-box"]:
    o={}
    for nm,W in (("closest lost",c),("failure",{k:v<=5 for k,v in h.items()})):
        g=lambda x:np.mean([auc(x[W[(e,b)]],x[~W[(e,b)]]) for b in BD]); o[nm]={"pocket size":r2(100*np.mean([auc(p[W[(e,b)]],p[~W[(e,b)]]) for bi,b in enumerate(BD) for pi,p in enumerate(p6) if e!="white-box" or pi!=bi])),"tenth score":r2(100*g(-es[:,9])),"first score":r2(100*g(-es[:,0]))}
        if e!="white-box": o[nm]["best returned score"]=r2(100*np.mean([auc(-Z[f"sims__{e}__{b}-efdef"].max(1)[W[(e,b)]],-Z[f"sims__{e}__{b}-efdef"].max(1)[~W[(e,b)]]) for b in BD]))
    out["F"][e]=o; print("F",e,o)
# ---- G guard: fourth build, fifth build, equal cost; H other workloads
print("G"); out["G"]={}
for e in E:
    z=np.load(f"{V}/bge-small__{e}__v1.npz"); w=np.load(f"{V}/bge-small__{e}__v3.npz"); th=json.load(open(f"{V}/bge-small__{e}__v3.json"))["threshold"]; G3=np.where((w["nq_D_S"]<th)[:,None],w["nq_U512_I"],w["nq_D_I"]); g=lambda I:[r2(100*first(I,Xb).mean()),r2(100*(hit(I,Xb)<=5).mean()),r2(100*(hit(I,Xb)==0).mean())]; a_,b_=first(G3,Xb),first(w["nq_EQ_I"],Xb); from math import comb; x_,y_=int((a_&~b_).sum()),int((b_&~a_).sum()); m_=x_+y_; o={"fourth build D, G, U512 [closest lost, failure, complete miss]":[g(z["nq_D_I"]),g(z["nq_G_I"]),g(z["nq_U512_I"])],"fifth build D, G, EQ, U512":[g(w["nq_D_I"]),g(G3),g(w["nq_EQ_I"]),g(w["nq_U512_I"])],"closest lost only with the guard, only with more effort, p":[x_,y_,min(1.0,2*sum(comb(m_,i) for i in range(min(x_,y_)+1))/2**m_) if m_ else 1.0]}; out["G"][e]=o; print("  ",e,json.dumps(o))
out["H"]={}
for em,q in (("bge-small","nq"),("bge-small","triviaqa"),("bge-small","popqa"),("marco","marco"),("minilm","nq")):
    J=np.load(f"{T}/exact_{em}.npz")[f"{q}_I"][:,:10]
    for e in E:
        p=f"{V}/{em}__{e}__v1.npz"
        if not os.path.exists(p): continue
        z=np.load(p); I,U=z[f"{q}_D_I"],z[f"{q}_U512_I"]; s=z[f"{q}_D_S"][:,0]; cal=z[f"{q}_cal"]; cf=hit(I,U)<=5; dif=np.array([b[0]!=a[0] for a,b in zip(I,U)]); lo=first(I,J); fa=hit(I,J)<=5; fu=hit(U,J)<=5; o={"closest lost, failure, complete miss %":[r2(100*lo.mean()),r2(100*fa.mean()),r2(100*(hit(I,J)==0).mean())]}
        def steps(m): i=np.where(m)[0]; i=i[np.argsort(s[i],kind="stable")]; k=len(i)*.05; return [i[int(round(t*k)):int(round((t+1)*k))] for t in range(20)]
        for nm,m in (("chosen half",cal),("other half",~cal)): o[nm]=[[r1(100*cf[i].mean()),r1(100*dif[i].mean()),r1(100*(fa&~fu)[i].mean())] for i in steps(m)[:5]]
        o["repeated in the other half at the threshold of 5%"]=r1(100*(s[~cal]<np.quantile(s[cal],.05)).mean()); out["H"][f"{em}|{q}|{e}"]=o; print("H",em,q,e,json.dumps(o))
json.dump(out,open(f"{S}/rev4.json","w"),indent=1); print("REV4_PART1_DONE")
