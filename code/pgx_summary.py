"""Summary of the extra pgvector runs (samples of 300,000 passages, random loading order, stream with queries from other fields). -> results/phaseV/pgx.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; E=np.load(f"{B}/results/phaseT/exact_bge-small.npz")["nq_I"][:,:10]; out={}; ov=lambda I,J:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,J)])
for v in ("rand300k","pages300k","shuffled"):
    f=f"{V}/x_pgvector__{v}.npz"
    if not os.path.exists(f): continue
    z=np.load(f); T=z["nq_truth"] if "nq_truth" in z.files else E; h=ov(z["nq_D_I"],T); out[v]={"recall":float(h.mean()/10),"zero%":100*float((h==0).mean()),"fail%":100*float((h<=5).mean()),"n_zero":int((h==0).sum())}
    if v!="shuffled": continue
    # one stream of NQ questions and queries from finance, science and medicine: one threshold for all; share and threshold set on a random half of the stream, everything reported on the other half
    s=np.concatenate([z["nq_D_S"][:,0],z["oos_D_S"][:,0]]); c=np.concatenate([ov(z["nq_D_I"],z["nq_U512_I"]),ov(z["oos_D_I"],z["oos_U512_I"])]); hu=ov(z["nq_U512_I"],E); n=len(h); isnq=np.arange(len(s))<n; R=[]
    def share(s,c):
        o=np.argsort(s,kind="stable"); st=len(o)/20; ys=[]
        for b in range(20):
            i=o[int(round(b*st)):int(round((b+1)*st))]; ys.append(round(100*float((c[i]<=5).mean()),1))
            if ys[-1]<10: return 5*(b+1),ys
        return 100,ys
    for seed in range(20):
        cal=np.zeros(len(s),bool); cal[np.random.default_rng(seed).permutation(len(s))[:len(s)//2]]=True; te=~cal; q=np.where(te&isnq)[0]; fail=lambda F:100*float((np.where(F[q],hu[q],h[q])<=5).mean()); t10=np.quantile(s[cal],.10); F10=s<=t10; own10=s<=np.quantile(s[cal&isnq],.10); sh,ys=share(s[cal],c[cal]); FS=s<=np.quantile(s[cal],sh/100); sq,_=share(s[cal&isnq],c[cal&isnq]); FQ=s<=np.quantile(s[cal&isnq],sq/100)
        R.append({"added queries, % of the stream":100*float((~isnq).mean()),"added queries, % of the repeated searches":100*float((~isnq[te&F10]).mean()),"NQ failures: default %":100*float((h[q]<=5).mean()),"NQ failures: 10% of the stream repeated %":fail(F10),"NQ failures: 10% of the NQ questions repeated %":fail(own10),"own share of the stream %":sh,"repeated with own share %":100*float(FS[te].mean()),"NQ failures: own share of the stream %":fail(FS),"own share, NQ only %":sq,"NQ failures: own share, NQ only %":fail(FQ)})
    out["stream"]={k:float(np.mean([r[k] for r in R])) for k in R[0]}|{"splits":20,"own share by split":[r["own share of the stream %"] for r in R]}
json.dump(out,open(f"{V}/pgx.json","w"),indent=1); print(json.dumps(out))
