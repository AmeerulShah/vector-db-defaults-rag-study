"""Do the same questions fail when the passages are inserted in another order? White-box: one build with random insertion order against the three builds in the original order. Products: pgvector with random insertion order against its earlier builds.
Also the guard when questions from other fields are mixed in. -> results/phaseT/shuffle_overlap.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; X=np.load(f"{T}/exact_bge-small.npz"); hit=lambda I,E:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,E)]); out={}
S=np.load(f"{T}/run_shuffled_M16_efc64_b0.npz"); W=[np.load(f"{T}/run_bge-small_M16_efc64_b{i}.npz") for i in range(3)]
for q in ("nq","triviaqa","popqa"):
    E=X[f"{q}_I"][:,:10]; s=hit(S[f"{q}_ef40_I"],E); w=[hit(x[f"{q}_ef40_I"],E) for x in W]; fs=s<=5; fw=[x<=5 for x in w]; pr=[(a,b) for a in range(3) for b in range(3) if a!=b]
    out[f"white-box|{q}"]={"recall shuffled, original":[float(s.mean()/10),float(np.mean([x.mean() for x in w])/10)],"complete misses % shuffled, original":[100*float((s==0).mean()),100*float(np.mean([(x==0).mean() for x in w]))],"failures % shuffled, original":[100*float(fs.mean()),100*float(np.mean([f.mean() for f in fw]))],
        "a failure in the original order also fails in the shuffled order %":100*float(np.mean([(fs&f).sum()/f.sum() for f in fw])),"a failure in the original order fails again in another original-order build %":100*float(np.mean([(fw[a]&fw[b]).sum()/fw[a].sum() for a,b in pr])),"a complete miss in the original order fails in the shuffled order %":100*float(np.mean([(fs&(x==0)).sum()/(x==0).sum() for x in w]))}
P=np.load(f"{B}/results/phaseS/per_query.npz"); ei=np.load(f"{B}/results/phaseS/exact_top200.npz")["idx"][:,:10]
def guard(D_S,oos_S,hD,hU,cD,cO):
    """one threshold on the mixed stream; returns failures left among the in-field questions and how the repeated searches split"""
    r={}; al=np.concatenate([D_S,oos_S]); m=len(D_S)
    for p in (10,15,20,25,30,40):
        t=np.quantile(al,p/100); f=D_S<=t; g=np.where(f,hU,hD); r[p]={"failures left %":100*float((g<=5).mean()),"share of repeated searches that are out-of-field %":100*float((oos_S<=t).sum()/((al<=t).sum())),"share of in-field questions repeated %":100*float(f.mean())}
    f=D_S<=np.quantile(D_S,.10); r["in-field questions alone, 10%: failures left %"]=100*float((np.where(f,hU,hD)<=5).mean()); k=0
    o=np.argsort(al,kind="stable"); c=np.concatenate([cD,cO])[o]; st=len(al)//20; r["yield per 5% band"]=[round(100*float((c[b*st:(b+1)*st]<=5).mean()),1) for b in range(20)]
    for b in range(20):
        k=b+1
        if r["yield per 5% band"][b]<10: break
    t=np.quantile(al,min(1,k*.05)); f=D_S<=t; r["own share %"]=5*k; r["own share: failures left %"]=100*float((np.where(f,hU,hD)<=5).mean()); r["own share: out-of-field share of repeated searches %"]=100*float((oos_S<=t).sum()/((al<=t).sum())); r["out-of-field share of the stream %"]=100*len(oos_S)/len(al); return r
ov=lambda A,C:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(A,C)])
E=X["nq_I"][:,:10]; hD,hU=hit(S["nq_ef40_I"],E),hit(S["nq_ef512_I"],E); out["mixed with other fields|white-box"]=guard(S["nq_ef40_S"][:,0],S["oos_ef40_S"][:,0],hD,hU,ov(S["nq_ef40_I"],S["nq_ef512_I"]),ov(S["oos_ef40_I"],S["oos_ef512_I"]))|{"failures default %":100*float((hD<=5).mean())}
f=f"{V}/x_pgvector__shuffled.npz"
if os.path.exists(f):
    z=np.load(f); v1=np.load(f"{V}/bge-small__pgvector__v1.npz")
    for q in ("nq","triviaqa","popqa"):
        E=X[f"{q}_I"][:,:10]; s=hit(z[f"{q}_D_I"],E); old=[hit(v1[f"{q}_D_I"],E)]+([hit(P[f"idx__pgvector__{b}-efdef"],ei) for b in ("dflt","dfltrep1","dfltrep2")] if q=="nq" else []); fs=s<=5; fo=[o<=5 for o in old]
        out[f"pgvector|{q}"]={"recall shuffled, original":[float(s.mean()/10),float(np.mean([o.mean() for o in old])/10)],"complete misses % shuffled, original":[100*float((s==0).mean()),100*float(np.mean([(o==0).mean() for o in old]))],"failures % shuffled, original":[100*float(fs.mean()),100*float(np.mean([x.mean() for x in fo]))],"a failure in the original order also fails in the shuffled order %":100*float(np.mean([(fs&x).sum()/x.sum() for x in fo])),"original-order builds":len(old)}
    E=X["nq_I"][:,:10]; hD,hU=hit(z["nq_D_I"],E),hit(z["nq_U512_I"],E); out["mixed with other fields|pgvector"]=guard(z["nq_D_S"][:,0],z["oos_D_S"][:,0],hD,hU,ov(z["nq_D_I"],z["nq_U512_I"]),ov(z["oos_D_I"],z["oos_U512_I"]))|{"failures default %":100*float((hD<=5).mean())}
json.dump(out,open(f"{T}/shuffle_overlap.json","w"),indent=1)
for k,v in out.items(): print(k,json.dumps({a:([round(x,2) for x in b] if isinstance(b,list) else (round(b,1) if isinstance(b,float) else b)) for a,b in v.items()}))
