"""Guard against more effort for all questions at the same cost (builds made by equal_cost.py, tag v3): failures, complete misses, answer loss, searches per second, and paired tests between the two. -> results/phaseV/equal.json"""
import json, os
from math import comb
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; M=["qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"]; E=["qdrant","weaviate","chroma","pgvector","milvus"]; X=np.load(f"{B}/results/phaseT/exact_bge-small.npz")["nq_I"][:,:10]; out={}
hit=lambda I:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,X)]); f=lambda m,k:f"{V}/answers_{m}/bge-small__nq__v3__{k}.json"
def mcn(b,c): n=b+c; return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n)
for e in E:
    p=f"{V}/bge-small__{e}__v3"
    if not os.path.exists(p+".npz"): continue
    z=np.load(p+".npz"); j=json.load(open(p+".json")); fl=z["nq_D_S"]<j["threshold"]; L={"D":z["nq_D_I"],"G":np.where(fl[:,None],z["nq_U512_I"],z["nq_D_I"]),"EQ":z["nq_EQ_I"],"U512":z["nq_U512_I"]}; h={k:hit(v) for k,v in L.items()}; te=~z["nq_cal"]
    u=j["used"]; o={"effort":j["effort at the same cost"],"repeated%":100*float(fl.mean()),"per_second":dict(zip(("D","G","EQ","U512"),[u["per_second"][k] for k in ("default","guard","effort","effort 512")])),"by round":u["by round"],"p99 ms":u["p99 ms"],"mean ms":u["mean ms"]}
    for k in L: o[k]={"recall":float(h[k].mean()/10),"fail%":100*float((h[k]<=5).mean()),"zero%":100*float((h[k]==0).mean()),"fail% on the half not used for the threshold":100*float((h[k][te]<=5).mean())}
    a,b=h["G"]<=5,h["EQ"]<=5; o["failures only with the guard, only with more effort, p"]=[int((a&~b).sum()),int((b&~a).sum()),mcn(int((a&~b).sum()),int((b&~a).sum()))]
    ms=[m for m in M if all(os.path.exists(f(m,k)) for k in ("exact",f"{e}_D",f"{e}_EQ",f"{e}_U512"))]
    if ms:
        A={k:[json.load(open(f(m,q))) for m in ms] for k,q in (("X","exact"),("D",f"{e}_D"),("EQ",f"{e}_EQ"),("U512",f"{e}_U512"))}; ks=sorted(map(int,A["X"][0])); q_={k:np.array([[y[str(i)]["ok"] for i in ks] for y in v],float) for k,v in A.items()}; q_["G"]=np.where(fl[ks][None],q_["U512"],q_["D"]); bt=np.random.default_rng(7).integers(0,len(ks),(10000,len(ks))); ci=lambda d:[100*float(d.mean())]+[100*float(x) for x in np.percentile(d[bt].mean(1),[2.5,97.5])]
        o["models"]=ms; o["loss"]={k:ci((q_["X"]-q_[k]).mean(0)) for k in ("D","G","EQ","U512")}; d=(q_["G"]-q_["EQ"]).mean(0); o["guard better by, points"]=ci(d); bm=d[bt].mean(1); o["p (two-sided, bootstrap)"]=float(min(1,2*min((bm<=0).mean(),(bm>=0).mean())))
    out[e]=o; print(e,json.dumps({k:v for k,v in o.items() if k not in ("by round","p99 ms","mean ms")}))
json.dump(out,open(f"{V}/equal.json","w"),indent=1); print("EQUAL2_DONE",list(out))
