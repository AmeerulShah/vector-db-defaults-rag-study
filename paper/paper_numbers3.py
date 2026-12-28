"""Every number, table and figure series of the paper, from stored results only. -> paper/gen/numbers3.json
A question is a BLIND SPOT of a product if the search does not return its closest passage (first of the exact ranking); a COMPLETE MISS returns none of the ten closest passages.
RQ1, RQ2: three default builds of each product; RQ3: white-box index; RQ4: fourth build (tag v1) and fifth build (tag v3, equal cost); RQ5: tags v1 and v5. Answer loss = accuracy with exact passages minus accuracy of the run, points, mean of the models."""
import glob, itertools, json, os, re
from math import comb
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; R=f"{B}/results/nq/"; OUT=f"{B}/paper/gen"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; BD=("dflt","dfltrep1","dfltrep2"); N={}
P=np.load(f"{S}/per_query.npz"); X2=np.load(f"{S}/exact_top200.npz"); ei,es=X2["idx"][:,:10],X2["sim"]; n=len(ei); XT={k:np.load(f"{T}/exact_{k}.npz") for k in ("bge-small","marco","minilm")}; Xb=XT["bge-small"]["nq_I"][:,:10]; qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]
hit=lambda I,J:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,J)]); lost=lambda I,J:np.array([int(b[0]) not in set(a.tolist()) for a,b in zip(I,J)]); pc=lambda x:100*float(np.mean(x)); bq=np.random.default_rng(7).integers(0,n,(10000,n))
def mcn(b,c): m=b+c; return 1.0 if m==0 else min(1.0,2*sum(comb(m,i) for i in range(min(b,c)+1))/2**m)
def auc(p,q): a=np.concatenate([p,q]).astype(float); u,i,c=np.unique(a,return_inverse=True,return_counts=True); r=(np.cumsum(c)-(c-1)/2)[i]; return 100*float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(q)))
AB=re.compile(r"\b(not (mentioned|specified|provided|stated|found|applicable|given|listed|in the passages|available|known|clear|explicitly|described|discussed|answered|included|sure|directly|enough|present|possible|identified|named|addressed|referenced|detailed|covered)|no (information|mention|answer|relevant|specific|details|data)|unknown|none|n/?a|cannot|can't|does not|do not|doesn't|don't|isn't|is not|unclear|unable|insufficient|there is no|no passages?|not answerable)\b",re.I)
# ---------------------------------------------------------------- RQ1
def old(run):
    A=[json.load(open(f"{R}answers_{g}/{run}__k10.json")) for g in M]; H=np.array([q for q,k in enumerate(qid) if k in A[0]]); return H,np.array([[a[qid[q]]["contains"] for q in H] for a in A],float),[[a[qid[q]]["answer"] or "" for q in H] for a in A]
H,ex,_=old("exact__default"); bt=np.random.default_rng(7).integers(0,len(H),(10000,len(H))); N["n"],N["n_ans"],N["acc_exact"]=n,len(H),pc(ex); ci=lambda d:[100*float(d.mean())]+[100*float(x) for x in np.percentile(d[bt].mean(1),[2.5,97.5])]
L={(e,b):P[f"idx__{e}__{b}-efdef"] for e in E for b in BD}; h={k:hit(v,ei) for k,v in L.items()}; c={k:lost(v,ei) for k,v in L.items()}; N["rq1"]={}; N["silence"]={}
for e in E:
    C=np.array([c[(e,b)] for b in BD]); K=np.array([h[(e,b)] for b in BD]); runs=[old(f"{e}__{b}-efdef") for b in BD]; ad=np.array([r[1] for r in runs]); d=(ex[None]-ad).mean(1); CH,KH=C[:,H],K[:,H]; o={"recall":float(K.mean()/10),"recall by build":[float(x.mean()/10) for x in K],"blind%":pc(C),"blind by build":[pc(x) for x in C],"zero%":pc(K==0),"zero by build":[pc(x==0) for x in K],"perfect%":pc(K==10),"passages lost per blind spot":float(np.mean([(10-k_[c_]).mean() for k_,c_ in zip(K,C)])),"share of the lost passages in blind spots %":100*float(np.mean([(10-k_)[c_].sum()/(10-k_).sum() for k_,c_ in zip(K,C)])),"kept, some lost %":pc((~C)&(K<10)),"blind but some returned %":pc(C&(K>0)),"loss":ci(d.mean(0)),"loss by build":[100*float(x.mean()) for x in d]}
    a=(d*CH).sum(0); t=d.sum(0); o["share of the loss in blind spots"]=[100*float(a.sum()/t.sum())]+[100*float(x) for x in np.percentile(a[bt].sum(1)/t[bt].sum(1),[2.5,97.5])]; b_=(d*~CH).sum(0); m_=(~CH).sum(0).astype(float); o["loss of the other questions"]=[100*float(b_.sum()/m_.sum())]+[100*float(x) for x in np.percentile(b_[bt].sum(1)/m_[bt].sum(1),[2.5,97.5])]; o["loss per blind spot"]=100*float(a.sum()/CH.sum())
    for k,g in (("none returned",KH==0),("closest lost, others returned",CH&(KH>0)),("closest returned, others lost",(~CH)&(KH<10)),("all returned",KH==10),("blind",CH),("others",~CH)):
        w=np.broadcast_to(g[:,None,:],ad.shape); x=np.broadcast_to(ex[None],ad.shape); o[k]={"n":int(g.sum()),"share%":pc(g),"exact%":100*float(x[w].mean()) if g.any() else None,"default%":100*float(ad[w].mean()) if g.any() else None,"loss, points":100*float((d*g).sum()/d.size)}
    N["rq1"][e]=o; s={}
    for nm,g in (("blind",CH),("complete miss",KH==0)):
        q=[0,0,0]
        for bi,r in enumerate(runs):
            for j in np.where(g[bi])[0]:
                for m in range(4): t_=r[2][m][j]; q[0 if r[1][m,j] else (1 if AB.search(t_) or not t_.strip() else 2)]+=1
        s[nm]={"correct, abstained, wrong %":[100*x/sum(q) for x in q]}
    N["silence"][e]=s; print(e,json.dumps({k:v for k,v in o.items() if not isinstance(v,dict)}),json.dumps(s))
    print("    ",{k:[round(v["share%"],1),v["exact%"] and round(v["exact%"],1),v["default%"] and round(v["default%"],1),round(v["loss, points"],2)] for k,v in o.items() if isinstance(v,dict)})
# relevance labels of NQ (made by people): share of blind spots with a labeled passage among the ten, exact search and product
QR=json.load(open(f"{B}/data/nq/qrels.json")); need={d for v in QR.values() for d in v}; pos={d:i for i,d in enumerate(json.load(open(f"{B}/data/nq/corpus_ids.json"))) if d in need}; LB=[{pos[d] for d in QR[k] if d in pos} for k in qid]; lab=lambda I:np.array([bool(set(a.tolist())&l) for a,l in zip(I,LB)]); le=lab(ei); N["labels: blind spots, exact, product %"]={e:[pc(np.concatenate([le[c[(e,b)]] for b in BD])),pc(np.concatenate([lab(L[(e,b)])[c[(e,b)]] for b in BD]))] for e in E}; print("labels",json.dumps(N["labels: blind spots, exact, product %"]))
# what does the harm: pgvector's blind spots, fourth build
fj=lambda m,t,k,q="nq",em="bge-small":f"{V}/answers_{m}/{em}__{q}__{t}__{k}.json"
def ans(ms,t,k,ks,q="nq",em="bge-small"): return np.array([[json.load(open(fj(m,t,k,q,em)))[str(int(i))]["ok"] for i in ks] for m in ms],float) if False else np.array([(lambda d:[d[str(int(i))]["ok"] for i in ks])(json.load(open(fj(m,t,k,q,em)))) for m in ms],float)
z1={e:np.load(f"{V}/bge-small__{e}__v1.npz") for e in E}; z3={e:np.load(f"{V}/bge-small__{e}__v3.npz") for e in E}; th3={e:json.load(open(f"{V}/bge-small__{e}__v3.json"))["threshold"] for e in E}; b1={e:lost(z1[e]["nq_D_I"],Xb) for e in E}; h1={e:hit(z1[e]["nq_D_I"],Xb) for e in E}; bl=np.array([q for q in H if b1["pgvector"][q]]); o={"n":len(bl)}
for k in ("exact","nc","pgvector_CF","pgvector_D","closed"):      # closed: no passages at all (closed_book.py)
    ms=[m for m in M if os.path.exists(fj(m,"v1",k))]
    if ms: o[k]={"models":ms,"correct%":pc(ans(ms,"v1",k,bl)),"exact, same models %":pc(ans(ms,"v1","exact",bl))}
N["cause"]=o; print("cause",json.dumps(o))
# graph against cluster index at the same average recall
W=[np.load(f"{T}/run_bge-small_M16_efc64_b{i}.npz") for i in range(3)]; WB=[w["nq_ef40_I"] for w in W]; IV=np.load(f"{T}/ivf_bge-small_L1638_b0.npz")["nq_p24_I"]; ms=[m for m in M if all(os.path.exists(fj(m,"v1",k)) for k in ("wbgraph","wbcluster","exact"))]; o={"models":ms}; A={k:ans(ms,"v1",k,H) for k in ("exact","wbgraph","wbcluster")}
for k,I,r in (("graph",WB[0],"wbgraph"),("cluster",IV,"wbcluster")):
    b=lost(I,Xb); f5=np.array([not (set(y[:5].tolist())&set(x.tolist())) for x,y in zip(I,Xb)]); s2=np.array([int(y[1]) not in set(x.tolist()) for x,y in zip(I,Xb)]); d=(A["exact"]-A[r]).mean(0); o[k]={"recall":float(hit(I,Xb).mean()/10),"blind%":pc(b),"zero%":pc(hit(I,Xb)==0),"blind spots that also lose the second, all of the first five %":[pc(s2[b]),pc(f5[b])],"passages lost per blind spot":float(10-hit(I,Xb)[b].mean()),"two closest lost %":pc(b&s2),"loss":ci(d),"loss per blind spot":100*float(d[b[H]].mean()),"loss of the others":100*float(d[~b[H]].mean())}
o["graph minus cluster"]=ci((A["wbcluster"]-A["wbgraph"]).mean(0)); N["index"]=o; print("index",json.dumps(o)); o={}
for e in E: b=np.concatenate([c[(e,x)] for x in BD]); I=np.concatenate([L[(e,x)] for x in BD]); X3=np.concatenate([ei]*3); o[e]=[pc(np.array([int(y[1]) not in set(x.tolist()) for x,y in zip(I[b],X3[b])])),pc(np.array([not (set(y[:5].tolist())&set(x.tolist())) for x,y in zip(I[b],X3[b])]))]
N["alone"]=o; print("blind spots that also lose the second, all first five %",json.dumps(o))
# ---------------------------------------------------------------- RQ2
cw=[lost(x,Xb) for x in WB]; hw=[hit(x,Xb) for x in WB]; f={e:[c[(e,b)] for b in BD] for e in E}; rep=lambda L_:float(np.mean([(a&b).sum()/a.sum() for a,b in itertools.permutations(L_,2)])); crs=lambda A_,B_:float(np.mean([(a&b).sum()/a.sum() for a in A_ for b in B_])); o={"matrix":{a:{b:100*(rep(f[a]) if a==b else crs(f[a],f[b])) for b in E}|{"white-box":100*crs(f[a],cw)} for a in E},"base":{b:pc(f[b]) for b in E}|{"white-box":pc(cw)},"white-box again":100*rep(cw),"ci":{}}
for a,fa in [(e,f[e]) for e in E]+[("white-box",cw)]: num=np.sum([(x&y).astype(float) for x,y in itertools.permutations(fa,2)],0); den=np.sum([2.0*x for x in fa],0); o["ci"][a]=[100*float(x) for x in np.percentile(num[bq].sum(1)/den[bq].sum(1),[2.5,97.5])]
o["matrix"]["white-box"]={b:100*crs(cw,f[b]) for b in E}|{"white-box":100*rep(cw)}; o["times"]={e:o["matrix"][e][e]/o["base"][e] for e in E}
def merge(*Q):
    r=np.zeros((n,10),np.int64)
    for q in range(n):
        d={}; [d.update(zip(I[q].tolist(),Sx[q].tolist())) for I,Sx in Q]; t=sorted(d,key=lambda i:-d[i])[:10]; r[q]=t+[-1]*(10-len(t))
    return r
ls=lambda e,b:(L[(e,b)],P[f"sims__{e}__{b}-efdef"]); p0=ls("pgvector","dflt"); w_=lambda I:int(lost(I,ei).sum()); o["merge"]={"pgvector alone":w_(p0[0]),"two pgvector builds":w_(merge(p0,ls("pgvector","dfltrep1"))),"pgvector + milvus":w_(merge(p0,ls("milvus","dflt"))),"independent pgvector + milvus":float(f["pgvector"][0].sum()*f["milvus"][0].sum()/n)}
sh=lost(np.load(f"{V}/x_pgvector__shuffled.npz")["nq_D_I"],Xb); sw=lost(np.load(f"{T}/run_shuffled_M16_efc64_b0.npz")["nq_ef40_I"],Xb); o["random order: blind spots that return %"]={"pgvector":100*float(np.mean([(sh&x).sum()/x.sum() for x in f["pgvector"]+[b1["pgvector"]]])),"white-box":100*float(np.mean([(sw&x).sum()/x.sum() for x in cw]))}; N["rq2"]=o; print("rq2",json.dumps(o))
# ---------------------------------------------------------------- RQ3
TI=np.load(f"{T}/top3000all_bge-small_nq.npy",mmap_mode="r"); rk={}
def ranks(q): return rk.setdefault(q,{int(x):i+1 for i,x in enumerate(np.asarray(TI[q]).tolist())})
LL=dict(L); [LL.__setitem__(("white-box",BD[i]),WB[i]) for i in range(3)]; cc=dict(c); [cc.__setitem__(("white-box",BD[i]),cw[i]) for i in range(3)]; hh=dict(h); [hh.__setitem__(("white-box",BD[i]),hw[i]) for i in range(3)]; o={"blind":{},"complete miss":{},"chance":{},"n":{}}
for a in E+["white-box"]:
    for b in E+["white-box"]:
        v,m0,ch=[],[],[]
        for x,y in (itertools.permutations(BD,2) if a==b else itertools.product(BD,BD)):
            for q in np.where(cc[(a,x)]&cc[(b,y)])[0]:
                r=set(ei[q].tolist()); wa=[i for i in LL[(a,x)][q].tolist() if i>=0 and i not in r]; sb=set(LL[(b,y)][q].tolist())
                if wa: v.append(len(set(wa)&sb)/len(wa))
                if hh[(a,x)][q]==0 and hh[(b,y)][q]==0:
                    R_=ranks(q); rb=[R_.get(int(i),3001) for i in sb if i>=0]; lo,hi=min(rb),max(rb); ra=[R_.get(int(i),3001) for i in wa]; m0.append(len(set(wa)&sb)/len(wa)); ch.append(sum(lo<=i<=hi for i in ra)/len(ra)*len(rb)/(hi-lo+1))
        o["blind"].setdefault(a,{})[b]=pc(v) if v else None; o["complete miss"].setdefault(a,{})[b]=pc(m0) if m0 else None; o["chance"].setdefault(a,{})[b]=pc(ch) if ch else None; o["n"].setdefault(a,{})[b]=[len(v),len(m0)]
N["same_wrong"]=o; print("same wrong passages, blind spots",json.dumps({a:{b:round(x) for b,x in v.items() if x is not None} for a,v in o["blind"].items()})); print("   complete misses",json.dumps({a:{b:round(x) for b,x in v.items() if x is not None} for a,v in o["complete miss"].items()})); print("   chance, same depth",json.dumps({a:{b:round(x,1) for b,x in v.items() if x is not None} for a,v in o["chance"].items()})); print("   n",json.dumps(o["n"]))
sr=json.load(open(f"{T}/stop_rank.json")); N["stop rank"]=[v for k,v in sr.items() if k.startswith("white-box")][0]; il=json.load(open(f"{T}/inlinks.json"))["nq"]; N["in-links: complete misses, others"]=[il["complete miss"]["in-links per right passage"],il["all others"]["in-links per right passage"]]
N["pocket"]={k:json.load(open(f"{T}/closest_{k}.json")) for k in ("bge-small_nq","marco_marco","minilm_nq") if os.path.exists(f"{T}/closest_{k}.json")}
o={"pgvector full":[pc(f["pgvector"]),pc([h[("pgvector",b)]==0 for b in BD]),N["rq1"]["pgvector"]["recall"]]}; q=[]
for v in ("rand300k","pages300k"): z=np.load(f"{V}/x_pgvector__{v}.npz"); I,J=z["nq_D_I"],z["nq_truth"]; o[v]=[pc(lost(I,J)),pc(hit(I,J)==0),float(hit(I,J).mean()/10)]; q.append((hit(I,J)==0).astype(float))
z0=np.mean([h[("pgvector",b)]==0 for b in BD],0).astype(float); y=(q[0]+q[1])/2; o["complete misses, full / samples"]=[float(z0.mean()/y.mean())]+[float(x) for x in np.percentile(z0[bq].mean(1)/y[bq].mean(1),[2.5,97.5])]; g=json.load(open(f"{T}/growth2.json")) if os.path.exists(f"{T}/growth2.json") else {}; w={}
for k,v in g.items(): w.setdefault(k.split("|")[0],[]).append([v["closest lost %"],v["complete miss %"],v["recall"]])
w["2681468"]=[[pc(a),pc(b==0),float(b.mean()/10)] for a,b in zip(cw,hw)]; o["white-box"]=w; N["growth"]=o; print("growth",json.dumps(o))
# ---------------------------------------------------------------- RQ4
o={}
for e in E:
    s=[P[f"sims__{e}__{b}-efdef"].max(1) for b in BD]; k=[c[(e,b)] for b in BD]; o[e]={"auc":float(np.mean([auc(-x[y],-x[~y]) for x,y in zip(s,k)])),"median score: blind returned, blind exact, others":[float(np.median(np.concatenate([x[y] for x,y in zip(s,k)]))),float(np.median(np.concatenate([es[:,0][y] for y in k]))),float(np.median(np.concatenate([x[~y] for x,y in zip(s,k)])))]}
N["signal"]=o; print("signal",json.dumps(o)); FN=json.load(open(f"{V}/final.json")); EQ=json.load(open(f"{V}/equal.json")); TAU=.10
better=lambda z,q,m="D",u="U512":np.array(z[f"{q}_{u}_S"][:,0] if z[f"{q}_{u}_S"].ndim==2 else z[f"{q}_{u}_S"])>np.array(z[f"{q}_{m}_S"][:,0] if z[f"{q}_{m}_S"].ndim==2 else z[f"{q}_{m}_S"])+1e-6
def own(s,g):
    i=np.argsort(s,kind="stable"); k=len(i)*.05; ys=[]
    for t in range(20):
        ys.append(100*float(g[i[int(round(t*k)):int(round((t+1)*k))]].mean()))
        if ys[-1]<100*TAU: return 5*(t+1),ys
    return 100,ys
o={}
for e in E:
    z=z1[e]; F=z["nq_G_F"]; g4=lost(z["nq_G_I"],Xb); w=z3[e]; fl=w["nq_D_S"]<th3[e]; LS={"D":w["nq_D_I"],"G":np.where(fl[:,None],w["nq_U512_I"],w["nq_D_I"]),"EQ":w["nq_EQ_I"],"U512":w["nq_U512_I"]}; bb={k:lost(v,Xb) for k,v in LS.items()}; zz={k:hit(v,Xb)==0 for k,v in LS.items()}; x=int((bb["G"]&~bb["EQ"]).sum()); y=int((bb["EQ"]&~bb["G"]).sum()); a4=FN["runs"][f"bge-small|nq|{e}"]["answers"]; q=EQ[e]
    s=z["nq_D_S"][:,0]; gp=-(s-z["nq_D_S"][:,9]); cal=z["nq_cal"]; bu=lost(z["nq_U512_I"],Xb); gf=lambda v:np.where(v<=np.quantile(v[cal],.10),bu,b1[e]); K=H; MO=[m for m in M if os.path.exists(fj(m,"v1",f"{e}_U512"))]; AX,AD,AU=[ans(MO,"v1",k,K) for k in ("exact",f"{e}_D",f"{e}_U512")]; ls_=lambda v:100*float((AX-np.where(v[K][None],AU,AD)).mean())
    o[e]={"fourth: blind D, G":[pc(b1[e]),pc(g4)],"fourth: complete miss D, G":[pc(h1[e]==0),pc(hit(z["nq_G_I"],Xb)==0)],"repeated searches that were blind %":pc(b1[e][F]),"fourth: loss D, G":[-a4["loss_D"][0],-a4["loss_G"][0]],"fifth: blind":{k:pc(v) for k,v in bb.items()},"fifth: complete miss":{k:pc(v) for k,v in zz.items()},"blind only with the guard, only with uniform effort, p":[x,y,mcn(x,y)],"fifth: loss":q["loss"],"guard better by, points":q["guard better by, points"],"p answers":q["p (two-sided, bootstrap)"],"per_second":q["per_second"],"by round":q["by round"],"p99":q["p99 ms"],"effort":q["effort"],"repeated%":q["repeated%"],"recovered, two builds %":100*(1-(-a4["loss_G"][0]+q["loss"]["G"][0])/(-a4["loss_D"][0]+q["loss"]["D"][0])),"recovered by build %":[100*(1-a4["loss_G"][0]/a4["loss_D"][0]),100*(1-q["loss"]["G"][0]/q["loss"]["D"][0])],
        "choice of the 10%: blind left with random, gap, best score":[pc(.9*b1[e]+.1*bu),pc(gf(-gp)),pc(gf(s))],"choice of the 10%: recovered answers % with gap, best score":[100*(1-ls_(v<=np.quantile(v[cal],.10))/ls_(np.zeros(n,bool))) for v in (-gp,s)],"curve":a4["curve"]}
    b_,g_=lost(z["nq_D_I"],Xb),better(z,"nq"); sh_,ys=own(s[cal],g_[cal]); FS=s<=np.quantile(s[cal],sh_/100) if sh_<100 else np.ones(n,bool); hs=np.where(FS,bu,b_); o[e]["own share"]={"share":sh_,"steps":ys,"test half: blind D, S":[pc(b_[~cal]),pc(hs[~cal])],"loss D, S":[ls_(np.zeros(n,bool)),ls_(FS)]}
    print(e,json.dumps({k:v for k,v in o[e].items() if k not in ("curve","by round")}))
for e in E:
    p=f"{V}/repeat_cost_{e}.json"
    if os.path.exists(p): o[e]["cost of a repeat"]=json.load(open(p))
N["guard"]=o; fam=[x for x in FN["mcnemar_guard_vs_default [emb,qset,engine,model,gained,lost,p,p_holm]"] if x[0]=="bge-small" and x[1]=="nq"]; N["guard answers: pairs, significant, largest corrected p"]=[len(fam),sum(x[7]<.05 for x in fam),max(x[7] for x in fam)]
# the guard as a running system uses it (guard.py, threshold from the last 1,000 searches)
from guard import Guard
o={}
for e in E:
    z=z1[e]; D={m:[list(zip(a.tolist(),b.tolist())) for a,b in zip(z[f"nq_{m}_I"],z[f"nq_{m}_S"])] for m in ("D","U512")}; r=[]
    for s in range(20):
        i=np.random.default_rng(s).permutation(n); g=Guard(lambda j,ef:D["D" if ef is None else "U512"][j]); k=np.array([int(Xb[j][0]) not in {a for a,_ in g(j)} for j in i]); r.append([pc(b1[e][i][g.warmup:]),pc(k[g.warmup:]),100*g.repeated/g.searches,100*g.yield_])
    o[e]=np.mean(r,0).tolist()
N["online: blind D, G, repeated, yield %"]=o; print("online",json.dumps(o))
# questions that the collection cannot answer, mixed in (pgvector, random loading order)
z=np.load(f"{V}/x_pgvector__shuffled.npz"); s=np.concatenate([z["nq_D_S"][:,0],z["oos_D_S"][:,0]]); g=np.concatenate([better(z,"nq"),better(z,"oos")]); b=lost(z["nq_D_I"],Xb); bu=lost(z["nq_U512_I"],Xb); nq=np.arange(len(s))<n; r=[]
for seed in range(200):      # threshold from a random half of all searches, result over all questions, mean of 200 random halves
    cal=np.zeros(len(s),bool); cal[np.random.default_rng(seed).permutation(len(s))[:len(s)//2]]=True; te=np.ones(len(s),bool); q=np.where(te&nq)[0]; left=lambda F:pc(np.where(F[q],bu[q],b[q])); F1=s<=np.quantile(s[cal],.10); sh_,_=own(s[cal],g[cal]); FS=s<=np.quantile(s[cal],sh_/100); r.append([pc(~nq),pc(~nq[te&F1]),pc(b[q]),left(F1),sh_,left(FS),pc(FS[te])])
N["stream: added queries % of all, of the repeated; blind D, G; own share, blind; repeated"]=np.mean(r,0).tolist(); print("stream",N["stream: added queries % of all, of the repeated; blind D, G; own share, blind; repeated"]); N["abstain"]=json.load(open(f"{S}/rev3.json"))["abstain"]; N["exact_ms pgvector"]=json.load(open(f"{V}/lat_bge-small__pgvector__v2.json"))["exact_ms"]["median"]
# ---------------------------------------------------------------- RQ5
o={}; an={q:json.load(open(f"{B}/data/qsets/{q}__bge-small_answerable.json")) for q in ("triviaqa","popqa")}; M5=[m for m in M if all(os.path.exists(fj(m,"v1",k,q)) for q in an for k in ["exact"]+[f"{e}_{x}" for e in E for x in ("D","U512")])]; N["rq5 models"]=M5; print("rq5 answers by",M5)
for em,qn in (("bge-small","nq"),("bge-small","triviaqa"),("bge-small","popqa"),("minilm","nq"),("minilm","triviaqa"),("minilm","popqa"),("marco","marco")):
    J=XT[em][f"{qn}_I"][:,:10]
    for e in E:
        r={}
        for tag in ("v1","v5","v6"):
            p=f"{V}/{em}__{e}__{tag}.npz"
            if not os.path.exists(p): continue
            z=np.load(p)
            if f"{qn}_D_I" not in z.files: continue
            s=z[f"{qn}_D_S"][:,0]; cal=z[f"{qn}_cal"]; D,U=lost(z[f"{qn}_D_I"],J),lost(z[f"{qn}_U512_I"],J); hD=hit(z[f"{qn}_D_I"],J); F=s<np.quantile(s[cal],.10); G=np.where(F,U,D); sh_,ys=own(s[cal],better(z,qn)[cal]); FS=s<=np.quantile(s[cal],sh_/100) if sh_<100 else np.ones(len(s),bool); SS=np.where(FS,U,D); x={"n":len(s),"recall":float(hD.mean()/10),"zero%":pc(hD==0),"blind%":pc(D),"guard%":pc(G),"repeated%":pc(F),"U512%":pc(U),"own share":sh_,"own: steps":ys,"own share: blind, test half D, S":[pc(D[~cal]),pc(SS[~cal])],"own share: blind, all":pc(SS)}
            if f"{qn}_EQ_I" in z.files: Q=lost(z[f"{qn}_EQ_I"],J); a,b=int((G&~Q).sum()),int((Q&~G).sum()); x|={"uniform same cost %":pc(Q),"blind only with the guard, only with uniform effort, p":[a,b,mcn(a,b)]}
            mx=z if f"{qn}_MX_I" in z.files else (np.load(p[:-4]+"mx.npz") if os.path.exists(p[:-4]+"mx.npz") else None)
            if mx is not None and f"{qn}_EQ_I" in z.files: ms_=mx[f"{qn}_MX_S"][:,0]; m0=lost(mx[f"{qn}_MX_I"],J); FM=ms_<np.quantile(ms_[cal],.05); MI=np.where(FM,U,m0); c2=lambda a_,b_:(lambda a,b:[a,b,mcn(a,b)])(int((a_&~b_).sum()),int((b_&~a_).sum())); x|={"mix %":pc(MI),"mix: before the repeats %":pc(m0),"mix: repeated %":pc(FM),"blind only with the mix, only with uniform effort, p":c2(MI,Q),"blind only with the mix, only with the guard, p":c2(MI,G)}
            if em=="bge-small" and qn in an: k=np.array(an[qn]); x["blind among answerable %"]=pc(D[k])
            if tag=="v1" and em=="bge-small" and qn in an and M5:
                ks=np.array(sorted(map(int,json.load(open(fj("llama32-3b","v1","exact",qn)))))); AX,AD,AU=[ans(M5,"v1",k,ks,qn) for k in ("exact",f"{e}_D",f"{e}_U512")]; l=lambda v:100*float((AX-np.where(v[ks][None],AU,AD)).mean()); dq=(AX-AD).mean(0); bk=np.random.default_rng(7).integers(0,len(ks),(10000,len(ks))); x["loss D [95%]"]=[100*float(dq.mean())]+[100*float(v) for v in np.percentile(dq[bk].mean(1),[2.5,97.5])]; x|={"loss D, G, S, U512":[l(np.zeros(len(s),bool)),l(F),l(FS),l(np.ones(len(s),bool))],"share of the loss in blind spots %":100*float((dq*D[ks]).sum()/dq.sum()),"loss of the others":100*float(dq[~D[ks]].mean()),"n answers":len(ks)}
            if tag in ("v5","v6") and em=="bge-small" and all(os.path.exists(fj("llama32-3b",tag,k,qn)) for k in ("exact",f"{e}_D",f"{e}_EQ",f"{e}_U512")):
                ks=np.array(sorted(map(int,json.load(open(fj("llama32-3b",tag,"exact",qn)))))); gA=lambda k:ans(["llama32-3b"],tag,k,ks,qn)[0]; AX,AD,AE,AU=[gA(k) for k in ("exact",f"{e}_D",f"{e}_EQ",f"{e}_U512")]; L_={"default":AD,"guard":np.where(F[ks],AU,AD),"uniform":AE,"512":AU}
                if mx is not None and os.path.exists(fj("llama32-3b",tag,f"{e}_MX",qn)): L_["mix"]=np.where(FM[ks],AU,gA(f"{e}_MX"))
                bk=np.random.default_rng(7).integers(0,len(ks),(10000,len(ks))); x["answers at equal cost: loss"]={k:100*float((AX-v).mean()) for k,v in L_.items()}; x["answers at equal cost, difference to uniform [95%]"]={k:[100*float((v-AE).mean())]+[100*float(w) for w in np.percentile((v-AE)[bk].mean(1),[2.5,97.5])] for k,v in L_.items() if k in ("guard","mix")}
            r[tag]=x
        if r: o[f"{em}|{qn}|{e}"]=r; print("rq5",em,qn,e,json.dumps({t:{k:(round(v,2) if isinstance(v,float) else ([round(w,2) if isinstance(w,float) else w for w in v] if isinstance(v,list) else v)) for k,v in x.items() if k!="own: steps"} for t,x in r.items()}))
N["rq5"]=o; o={}
for em,qn in (("marco","marco"),("minilm","nq")):
    J=XT[em][f"{qn}_I"][:,:10]; I=[np.load(f"{T}/run_{em}_M16_efc64_b{i}.npz")[f"{qn}_ef40_I"] for i in range(3)]; k=[lost(x,J) for x in I]; o[em]={"recall":float(np.mean([hit(x,J).mean()/10 for x in I])),"blind%":pc(k),"zero%":pc([hit(x,J)==0 for x in I]),"again%":100*rep(k)}
N["white-box, other"]=o; print("white-box other",json.dumps(o)); D_=np.load(f"{T}/run_bge-small_M32_efc200_b0.npz")["nq_ef40_I"]; N["dense white-box: blind, complete miss, recall"]=[pc(lost(D_,Xb)),pc(hit(D_,Xb)==0),float(hit(D_,Xb).mean()/10)]; print("dense",N["dense white-box: blind, complete miss, recall"])
LG="".join(open(p_).read() for p_ in (f"{B}/logs/phaseV_bge-small.log",) if os.path.exists(p_))
for t in ("b16","d32"):      # pgvector, default graph and denser graph (M=32, ef_c=200), measured the same way on the same day (equal_cost.py)
    p=f"{V}/bge-small__pgvector__{t}"
    if not os.path.exists(p+".npz"): continue
    z=np.load(p+".npz"); j=json.load(open(p+".json")); u=j["used"]; fl=z["nq_D_S"]<j["threshold"]; I_={"D":z["nq_D_I"],"EQ":z["nq_EQ_I"],"U512":z["nq_U512_I"],"G":np.where(fl[:,None],z["nq_U512_I"],z["nq_D_I"])}; ps={"D":u["per_second"]["default"],"G":u["per_second"]["guard"],"EQ":u["per_second"]["effort"],"U512":u["per_second"]["effort 512"]}
    if u.get("mix"): I_["M"]=np.where((z["nq_MX_S"]<u["mix"]["threshold"])[:,None],z["nq_U512_I"],z["nq_MX_I"]); ps["M"]=u["mix"]["per_second"]
    b={k:lost(v,Xb) for k,v in I_.items()}; o={"blind":{k:pc(v) for k,v in b.items()},"complete miss":{k:pc(hit(v,Xb)==0) for k,v in I_.items()},"recall":{k:float(hit(v,Xb).mean()/10) for k,v in I_.items()},"effort":u["effort"],"mix effort":(u.get("mix") or {}).get("effort"),"per_second":ps,"by round":u["by round"],"mix by round":(u.get("mix") or {}).get("by round"),"p99 ms":u["p99 ms"]|{"mix":(u.get("mix") or {}).get("p99 ms")},"load s":[int(x) for x in re.findall(rf"pgvector__{t}: load (\d+)s",LG)][-1:],"index, table bytes":[[int(y) for y in x] for x in re.findall(rf"pgvector__{t}: load \d+s\nindex, table bytes \((\d+), (\d+)\)",LG)][-1:]}
    ms=[m for m in M if all(os.path.exists(fj(m,t,k)) for k in ("exact","pgvector_D","pgvector_EQ","pgvector_U512"))]
    if ms:
        A={k:ans(ms,t,k,H) for k in ("exact","pgvector_D","pgvector_EQ","pgvector_U512")}; g_=np.where(fl[H][None],A["pgvector_U512"],A["pgvector_D"]); o["answers"]={"models":ms,"loss D, G, EQ, U512":[ci((A["exact"]-v).mean(0)) for v in (A["pgvector_D"],g_,A["pgvector_EQ"],A["pgvector_U512"])]}
    N.setdefault("dense pgvector",{})[t]=o; print("dense pgvector",t,json.dumps(o))
for k_,p_ in (("measures","measures"),("measures, other sets","measures2"),("extra","extra5"),("metamorphic test","meta"),("score as a sign","auc"),("rev6","rev6"),("keyword search","kw"),("answers that turn","gross"),("choice by the test","choose"),("round 8","round8"),("round 9","round9"),("round 10","round10"),("equal cost, corrected","equalcheck")): N[k_]=json.load(open(f"{S}/{p_}.json"))
PQ=[np.load(f"{T}/pockets_closest_b{i}_bge-small_nq.npz")["PC"] for i in range(3)]; md=lambda k:float(np.mean([np.median(p[m]) for p,m in zip(PQ,[c_ if k else ~c_ for c_ in cw])])); o={"full":{"blind":md(1),"others":md(0),"by build":[[float(np.median(p[m])),float(np.median(p[~m]))] for p,m in zip(PQ,cw)]}}      # length of the list that a search needs to reach the closest passage, medians over questions, mean of the builds
if os.path.exists(f"{T}/pocket_samples.json"): q=[v for k,v in json.load(open(f"{T}/pocket_samples.json")).items() if k.startswith("300000|")]; o["samples"]={"draws":len(q),"blind":float(np.mean([v["list needed, blind spots: quartiles"][1] for v in q])),"others":float(np.mean([v["list needed, other questions: quartiles"][1] for v in q])),"by draw":[v["list needed, blind spots: quartiles"][1] for v in q]}; N["pocket sizes"]=o; print("pocket sizes",json.dumps(o))
RF=sorted(glob.glob(f"{V}/rates_*.json")); RJ=[json.load(open(f)) for f in RF if "pilot" not in f]      # rates of guard and uniform effort with the questions of every set (equal_rates.py)
if RJ: N["rates on every question set"]={"ratios":{f"{r['emb']}|{k}|{r['engine']}":float(np.median(v["uniform"]["by round"][1:])/np.median(v["guard"]["by round"][1:])) for r in RJ for k,v in r["sets"].items()},"rates":{f"{r['emb']}|{k}|{r['engine']}":{m:x["per_second"] for m,x in v.items()} for r in RJ for k,v in r["sets"].items()}}; print("rates",json.dumps(N["rates on every question set"]["ratios"]))
json.dump(N,open(f"{OUT}/numbers3.json","w"),indent=1,default=float); print("NUMBERS3_DONE")
