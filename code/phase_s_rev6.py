"""Extra analyses from stored results: the questions that keep the closest passage but lose others, blind spots of the cluster index in other indexes, number and interval of the shared wrong passages, answer loss per language model, guard on the half that did not set its threshold, blind spots against lost passages. -> results/phaseS/rev6.json"""
import itertools, json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=f"{B}/results/phaseS"; T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; BD=("dflt","dfltrep1","dfltrep2"); out={}
P=np.load(f"{S}/per_query.npz"); ei=np.load(f"{S}/exact_top200.npz")["idx"][:,:10]; n=len(ei); XT={k:np.load(f"{T}/exact_{k}.npz") for k in ("bge-small","marco","minilm")}; Xb=XT["bge-small"]["nq_I"][:,:10]; pc=lambda x:100*float(np.mean(x))
lostm=lambda I,J:np.array([[int(x) not in s for x in b] for b,s in ((b,set(a.tolist())) for a,b in zip(I,J))]); L={(e,b):lostm(P[f"idx__{e}__{b}-efdef"],ei) for e in E for b in BD}
# three groups of questions
o={}
for e in E:
    K=np.concatenate([L[e,b] for b in BD]); r=~K[:,0]&K.any(1); k=K[r].sum(1); o[e]={"keep the closest, lose others %":pc(r),"passages lost per such question":float(k.mean()),"of them at most two lost %":pc(k<=2),"at most three %":pc(k<=3),"mean rank of what they lose":float(np.mean(np.where(K[r])[1]+1)),"blind spots / lost passages":float(K[:,0].mean()/K.mean())}
out["third group"]=o; print("third group",json.dumps(o)); 
# ratio of blind spots to lost passages on every pair of product and question set (default search)
o={}
for em,q in (("bge-small","triviaqa"),("bge-small","popqa"),("marco","marco"),("minilm","nq")):
    J=XT[em][f"{q}_I"][:,:10]
    for e in E:
        p=[x for x in (f"{V}/{em}__{e}__v5.npz",f"{V}/{em}__{e}__v1.npz") if os.path.exists(x)]
        if p: k=lostm(np.load(p[0])[f"{q}_D_I"],J); o[f"{em}|{q}|{e}"]=[float(k[:,0].mean()/k.mean()),pc(k[:,0]),pc(k)]
out["blind spots / lost passages"]=o; a=[v[0] for v in o.values()]+[v["blind spots / lost passages"] for v in out["third group"].values()]; print("ratio",min(a),max(a),len(a))
# cluster index (IVF): overlap with the graph indexes
iv=lostm(np.load(f"{T}/ivf_bge-small_L1638_b0.npz")["nq_p24_I"],Xb)[:,0]; W=[lostm(np.load(f"{T}/run_bge-small_M16_efc64_b{i}.npz")["nq_ef40_I"],Xb)[:,0] for i in range(3)]; b1={e:lostm(np.load(f"{V}/bge-small__{e}__v1.npz")["nq_D_I"],Xb)[:,0] for e in E}
f=lambda a,b:100*float((a&b).sum()/a.sum()); o={"blind %":pc(iv),"its blind spots that are also blind in":{e:f(iv,b1[e]) for e in E}|{"white-box graph":float(np.mean([f(iv,w) for w in W]))},"base rate":{e:pc(b1[e]) for e in E}|{"white-box graph":float(np.mean([pc(w) for w in W]))},"blind spots of the other index that are also blind in the cluster index":{e:f(b1[e],iv) for e in E}|{"white-box graph":float(np.mean([f(w,iv) for w in W]))}}
z=np.array([not (set(a.tolist())&set(b.tolist())) for a,b in zip(P["idx__pgvector__dflt-efdef"],ei)]); o["complete misses of pgvector that are blind in the cluster index %"]=f(z,iv); out["cluster index"]=o; print("cluster",json.dumps(o))
# wrong passages shared by two products when both lose all ten: questions, interval (resampling questions)
TI=np.load(f"{T}/top3000all_bge-small_nq.npy",mmap_mode="r"); rk={}; ranks=lambda q:rk.setdefault(q,{int(x):i+1 for i,x in enumerate(np.asarray(TI[q]).tolist())}); D={}
for a,b in itertools.permutations(E,2):
    for x,y in itertools.product(BD,BD):
        for q in np.where(L[a,x].all(1)&L[b,y].all(1))[0]:
            wa=[i for i in P[f"idx__{a}__{x}-efdef"][q].tolist() if i>=0]; sb=set(P[f"idx__{b}__{y}-efdef"][q].tolist())-{-1}; R=ranks(q); rb=[R.get(int(i),3001) for i in sb]; lo,hi=min(rb),max(rb); ra=[R.get(int(i),3001) for i in wa]; D.setdefault((a,b),{}).setdefault(int(q),[]).append([len(set(wa)&sb)/len(wa),sum(lo<=i<=hi for i in ra)/len(ra)*len(rb)/(hi-lo+1)])
allq=sorted({q for d in D.values() for q in d}); pairs=[p for p in D]; mt={p:{q:np.mean(v,0) for q,v in D[p].items()} for p in pairs}; wn={p:{q:len(v) for q,v in D[p].items()} for p in pairs}
def stat(cnt): r=[]; [r.append([np.average([mt[p][q][k] for q in mt[p] if cnt.get(q)],weights=[wn[p][q]*cnt[q] for q in mt[p] if cnt.get(q)]) for k in (0,1)]) for p in pairs if any(cnt.get(q) for q in mt[p])]; return np.mean(r,0)
g=np.random.default_rng(7); bs=[]
for _ in range(2000): c=np.bincount(g.integers(0,len(allq),len(allq)),minlength=len(allq)); bs.append(stat({q:int(c[i]) for i,q in enumerate(allq)}))
s0=stat({q:1 for q in allq}); bs=np.array(bs); o={"questions":len(allq),"questions per pair, min, max":[min(len(v) for v in D.values()),max(len(v) for v in D.values())],"pairs":len(pairs),"shared wrong %":[100*float(s0[0])]+[100*float(v) for v in np.percentile(bs[:,0],[2.5,97.5])],"same depth, chance %":[100*float(s0[1])]+[100*float(v) for v in np.percentile(bs[:,1],[2.5,97.5])],"ratio":[float(s0[0]/s0[1])]+[float(v) for v in np.percentile(bs[:,0]/bs[:,1],[2.5,97.5])]}; out["shared wrong passages"]=o; print("shared wrong",json.dumps(o))
# answer loss per language model, default builds
qid=[str(x) for x in json.load(open(f"{B}/data/nq/query_ids.json"))]; o={}
for m in M:
    A=json.load(open(f"{B}/results/nq/answers_{m}/exact__default__k10.json")); H=[q for q in range(n) if qid[q] in A]; ex=np.array([A[qid[q]]["contains"] for q in H],float); o[m]={"exact % correct":pc(ex)}
    for e in E:
        d=[]; bl=[]
        for b in BD: Z=json.load(open(f"{B}/results/nq/answers_{m}/{e}__{b}-efdef__k10.json")); y=np.array([Z[qid[q]]["contains"] for q in H],float); d.append(ex-y); bl.append(L[e,b][H,0])
        d,bl=np.array(d),np.array(bl); o[m][e]=[100*float(d.mean()),100*float((d*bl).sum()/d.sum())]
out["per model: loss, share in blind spots %"]=o; print("per model",json.dumps({m:{k:([round(x,1) for x in v] if isinstance(v,list) else round(v,1)) for k,v in r.items()} for m,r in o.items()}))
# guard measured only on the half of the questions that did not set the threshold; share of the blind spots removed on every question set
o={}
for em,q in (("bge-small","nq"),("bge-small","triviaqa"),("bge-small","popqa"),("marco","marco")):
    J=XT[em][f"{q}_I"][:,:10]
    for e in E:
        for t in ("v1","v5","v6"):
            p=f"{V}/{em}__{e}__{t}.npz"
            if not os.path.exists(p): continue
            z=np.load(p); s=z[f"{q}_D_S"][:,0]; c=z[f"{q}_cal"]; b=lostm(z[f"{q}_D_I"],J)[:,0]; u=lostm(z[f"{q}_U512_I"],J)[:,0]; F=s<np.quantile(s[c],.10); r=np.where(F,u,b); o.setdefault(f"{em}|{q}",{}).setdefault(e,{})[t]={"default, guard % (all)":[pc(b),pc(r)],"default, guard % (other half)":[pc(b[~c]),pc(r[~c])],"removed %":100*(1-r.mean()/b.mean())}
out["guard"]=o; [print("guard",k,{e:{t:[round(x,1) for x in w["default, guard % (all)"]+w["default, guard % (other half)"]+[w["removed %"]]] for t,w in v.items()} for e,v in d.items()}) for k,d in o.items()]
json.dump(out,open(f"{S}/rev6.json","w"),indent=1); print("REV6_DONE")
