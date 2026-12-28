"""Do the results of the comparison at equal cost hold when the effort is corrected for the rates that were measured on every question set? For each product and set, the time per search is a straight line through the default effort and the uniform effort of the comparison; the corrected effort is the one at which the uniform effort takes as long as the guard on this set. Blind spots there: linear in the logarithm of the effort between the measured efforts. -> results/phaseS/equalcheck.json"""
import glob, json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; T=f"{B}/results/phaseT"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; DEF=dict(qdrant=100,weaviate=100,chroma=100,milvus=16,pgvector=40); MX=dict(qdrant=132,weaviate=203,chroma=128,milvus=48,pgvector=78); XT={k:np.load(f"{T}/exact_{k}.npz") for k in ("bge-small","marco")}; miss=lambda I,J:~(I==J[:,:1]).any(1); o={}
for em,q in (("bge-small","nq"),("marco","marco"),("bge-small","triviaqa"),("bge-small","popqa")):
    J=XT[em][f"{q}_I"][:,:10]
    for e in E:
        f=f"{V}/rates_{em}__{e}.json"
        if not os.path.exists(f): continue
        r=json.load(open(f)); a={m:float(np.median(v["by round"][1:])) for m,v in r["sets"][q].items()}; EQ=r["effort"]; td,tg,tu=[1/a[m] for m in ("default","guard","uniform")]; ef=DEF[e]+(EQ-DEF[e])*(tg-td)/(tu-td)
        p=next(x for x in (f"{V}/{em}__{e}__{t}.npz" for t in ("v6","v5","v1")) if os.path.exists(x) and f"{q}_EQ_I" in np.load(x).files); z=np.load(p); s=z[f"{q}_D_S"]; s=s[:,0] if s.ndim==2 else s; g=s<np.quantile(s[z[f"{q}_cal"]],.10); b={k:miss(z[f"{q}_{k}_I"],J) for k in ("D","EQ","U512")}; G=np.where(g,b["U512"],b["D"]); xs=[DEF[e],EQ,500 if e=="weaviate" else 512]; ys=[100*b[k].mean() for k in ("D","EQ","U512")]
        zm=z if f"{q}_MX_I" in z.files else (np.load(p[:-4]+"mx.npz") if os.path.exists(p[:-4]+"mx.npz") else None)
        if zm is not None and f"{q}_MX_I" in zm.files: xs.insert(1,MX[e]); ys.insert(1,100*miss(zm[f"{q}_MX_I"],J).mean())
        y=float(np.interp(np.log(ef),np.log(xs),ys)); o[f"{em}|{q}|{e}"]={"uniform / guard, rate":a["uniform"]/a["guard"],"corrected effort":ef,"guard %":100*float(G.mean()),"uniform %":100*float(b["EQ"].mean()),"uniform % at the corrected effort":y}; print(em,q,e,{k:round(v,2) for k,v in o[f"{em}|{q}|{e}"].items()},"SIGN CHANGES" if (y-100*G.mean())*(100*b["EQ"].mean()-100*G.mean())<0 else "")
from math import comb      # Weaviate with the uniform effort 203, whose results are stored (MX): paired test against the guard, and the rates of both if measured (u203_rates_*.json)
def pair(a,b): x,y=int((a&~b).sum()),int((~a&b).sum()); n=x+y; k=min(x,y); return x,y,min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
w={}
for em,q in (("bge-small","nq"),("marco","marco"),("bge-small","triviaqa"),("bge-small","popqa")):
    J=XT[em][f"{q}_I"][:,:10]; z=np.load(f"{V}/{em}__weaviate__v5.npz"); s=z[f"{q}_D_S"]; s=s[:,0] if s.ndim==2 else s; g=s<np.quantile(s[z[f"{q}_cal"]],.10); G=np.where(g,miss(z[f"{q}_U512_I"],J),miss(z[f"{q}_D_I"],J)); U=miss(z[f"{q}_MX_I"],J); f=f"{V}/u203_rates_{em}__weaviate.json"; r=None
    if os.path.exists(f): a=json.load(open(f))["sets"][q]; r=float(np.median(a["uniform"]["by round"][1:])/np.median(a["guard"]["by round"][1:]))
    w[f"{em}|{q}|weaviate"]={"guard %":100*float(G.mean()),"effort 203 %":100*float(U.mean()),"only guard, only effort 203, p":pair(G,U),"effort 203 / guard, rate":r}; print("203",em,q,w[f"{em}|{q}|weaviate"])
json.dump({"cases":o,"Weaviate, effort 203":w},open(f"{B}/results/phaseS/equalcheck.json","w"),indent=1); print("EQUALCHECK_DONE")
