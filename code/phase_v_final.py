"""Final numbers of RQ4 (live guard, same build) and RQ5 (other questions, other embedding model). Uses only phase V search runs and answers. -> results/phaseV/final.json
Guard: threshold = lowest 10% of best scores on a random half of the workload (no labels). Self-set share: bands of 5% from the lowest score up, stop after the first band in which fewer than 10% of the repeated searches were repaired
(first and second result share at most 5 of 10 passages), measured on the same half, applied to all questions."""
import glob, json, math, os, sys
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; ENG=("qdrant","weaviate","chroma","pgvector","milvus"); QN=("nq","triviaqa","popqa"); MODELS=("qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"); TAU=.10
rec=lambda I,E:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,E)])
def auc(p,q):
    a=np.concatenate([p,q]); u,inv,c=np.unique(a,return_inverse=True,return_counts=True); r=(np.cumsum(c)-(c-1)/2)[inv]; return 1-(r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(q))
def mcn(b,c):
    m=b+c; k=min(b,c); return 1.0 if m==0 else min(1.0,2*sum(math.comb(m,i) for i in range(k+1))/2**m)
def holm(p):
    o=np.argsort(p); q=np.empty(len(p)); run=0
    for r,i in enumerate(o): run=max(run,(len(p)-r)*p[i]); q[i]=min(1,run)
    return q
def share_by_yield(s,c):
    """s: best scores, c: overlap of first and second result, both on the calibration half -> share in %"""
    o=np.argsort(s,kind="stable"); n=len(o); st=n/20; ys=[]
    for b in range(20):
        i=o[int(round(b*st)):int(round((b+1)*st))]; y=float((c[i]<=5).mean()); ys.append(round(100*y,1))
        if y<TAU: return max(5,5*(b+1)),ys
    return 100,ys
out={}; fam=[]
for emb,SETS in (("bge-small",QN),("minilm",QN),("marco",("marco",))):
    xf=f"{B}/results/phaseT/exact_{emb}.npz"
    if not os.path.exists(xf): continue
    X=np.load(xf)
    for e in ENG:
        f=f"{V}/{emb}__{e}__v1.npz"
        if not os.path.exists(f): continue
        z=np.load(f); meta=json.load(open(f[:-4]+".json")); Z={k:z[k] for k in z.files}
        for qn in SETS:
            E=X[f"{qn}_I"][:,:10]; n=len(E); D,U,G=[Z[f"{qn}_{m}_I"] for m in ("D","U512","G")]; hd,hu=rec(D,E),rec(U,E); s=Z[f"{qn}_D_S"][:,0]; cal=Z[f"{qn}_cal"]; F=Z[f"{qn}_G_F"]; hg=np.where(F,hu,hd)
            live=float(np.mean([set(a.tolist())==set(b.tolist()) for a,b in zip(G,np.where(F[:,None],U,D))])); c=rec(D,U); sh,ys=share_by_yield(s[cal],c[cal]); FS=s<=np.quantile(s[cal],sh/100) if sh<100 else np.ones(n,bool); hs=np.where(FS,hu,hd)
            st=lambda h:{"recall":float(h.mean()/10),"zero%":100*float((h==0).mean()),"fail%":100*float((h<=5).mean()),"n_zero":int((h==0).sum()),"n_fail":int((h<=5).sum())}
            r={"n":n,"D":st(hd),"G":st(hg),"S":st(hs)|{"share%":sh,"flagged%":100*float(FS.mean()),"yields":ys},"live guard equals mix of its two searches":live,"S_test":{"n":int((~cal).sum()),"fail D%":100*float((hd[~cal]<=5).mean()),"fail S%":100*float((hs[~cal]<=5).mean()),"fail G%":100*float((hg[~cal]<=5).mean()),"zero G%":100*float((hg[~cal]==0).mean()),"zero D%":100*float((hd[~cal]==0).mean()),"zero S%":100*float((hs[~cal]==0).mean()),"recall D":float(hd[~cal].mean()/10),"recall S":float(hs[~cal].mean()/10),"repeated%":100*float(FS[~cal].mean()),"unrepeated searches a second search would change %":100*float((c[~cal&~FS]<=5).mean()) if (~cal&~FS).any() else 0.0},
               "yield of the guard: repeated searches repaired %":100*float((c[F]<=5).mean()),"repeated searches that had failed %":100*float((hd[F]<=5).mean()),"flagged%":100*float(F.mean()),"auc_zero":float(auc(s[hd==0],s[hd>0])) if (hd==0).sum()>4 else None,"auc_fail":float(auc(s[hd<=5],s[hd>5])) if (hd<=5).sum()>4 else None,"U":{m:st(rec(Z[f"{qn}_{m}_I"],E)) for m in ("U128","U256","U512")},"ms":{m:meta["lat_ms"][f"{qn}_{m}"] for m in ("D","U128","U256","U512","G")}}
            A={}
            for m in MODELS:
                p=lambda k:f"{V}/answers_{m}/{emb}__{qn}__v1__{k}.json"
                if not all(os.path.exists(p(k)) for k in ("exact",f"{e}_D",f"{e}_U512")): continue
                ex=json.load(open(p("exact"))); K=np.array(sorted(map(int,ex))); L=lambda k:(lambda d:np.array([d[str(i)]["ok"] for i in K],float))(json.load(open(p(k)))); A[m]={"K":K,"ex":L("exact"),"D":L(f"{e}_D"),"U512":L(f"{e}_U512")}|{k:L(f"{e}_{k}") for k in ("U128","U256","KW") if os.path.exists(p(f"{e}_{k}"))}
            if A:
                ms=list(A); K=A[ms[0]]["K"]; k=len(K); ex=np.stack([A[m]["ex"] for m in ms]); AD=np.stack([A[m]["D"] for m in ms]); AU=np.stack([A[m]["U512"] for m in ms]); rng=np.random.default_rng(7); bt=rng.integers(0,k,(10000,k))
                ci=lambda M:(lambda d:[100*float(d.mean())]+[100*float(x) for x in np.percentile(d[bt].mean(1),[2.5,97.5])])((M-ex).mean(0)); AG=np.where(F[K],AU,AD); AS=np.where(FS[K],AU,AD); hk=hd[K]
                a={"models":ms,"n":k,"acc_exact":100*float(ex.mean()),"loss_D":ci(AD),"loss_G":ci(AG),"loss_S":ci(AS),"loss_U512":ci(AU)}
                for u in ("U128","U256","KW"):      # KW: the guard with a keyword search as its second search
                    if all(u in A[m] for m in ms): a[f"loss_{u}"]=ci(np.stack([A[m][u] for m in ms]))
                dif=lambda M:(lambda d:[100*float(d.mean())]+[100*float(x) for x in np.percentile(d[bt].mean(1),[2.5,97.5])])(M.mean(0)); a["gain_G"]=dif(AG-AD)      # points won by the guard over the default search, with interval
                for u in ("U128","U256","U512"):
                    if all(u in A[m] for m in ms): a[f"guard_minus_{u}"]=dif(AG-np.stack([A[m][u] for m in ms]))
                a["recovered_G%"]=100*(1-a["loss_G"][0]/a["loss_D"][0]) if a["loss_D"][0]<0 else None; a["recovered_S%"]=100*(1-a["loss_S"][0]/a["loss_D"][0]) if a["loss_D"][0]<0 else None
                for g,mk in (("zero",hk==0),("part",(hk>0)&(hk<=5)),("near",(hk>5)&(hk<10)),("perfect",hk==10)):
                    a[g]={"n":int(mk.sum()),"acc_exact":100*float(ex[:,mk].mean()) if mk.any() else None,"acc_D":100*float(AD[:,mk].mean()) if mk.any() else None,"contrib":100*float((AD-ex)[:,mk].sum()/len(ms)/k)}
                a["loss_share_fail%"]=100*(a["zero"]["contrib"]+a["part"]["contrib"])/a["loss_D"][0] if a["loss_D"][0]<0 else None; a["fail_share_of_questions%"]=100*float((hk<=5).mean())
                sk=s[K]; cv=[]
                for p_ in (0,1,2,3,4,5,6,8,10,12,15,20,30,50,100):
                    fl=np.zeros(k,bool) if p_==0 else (np.ones(k,bool) if p_==100 else sk<=np.quantile(s[cal],p_/100)); cv.append([p_,100*float((np.where(fl,AU,AD)-ex).mean()),100*float(fl.mean())])
                a["curve"]=cv; r2=np.random.default_rng(5); a["random10_loss"]=float(np.mean([100*float((np.where(np.isin(np.arange(k),r2.permutation(k)[:k//10]),AU,AD)-ex).mean()) for _ in range(200)]))
                for i,m in enumerate(ms):
                    b=int(((AG[i]==1)&(AD[i]==0)).sum()); c_=int(((AG[i]==0)&(AD[i]==1)).sum()); fam.append([emb,qn,e,m,b,c_,mcn(b,c_)])
                r["answers"]=a
            out[f"{emb}|{qn}|{e}"]=r
for key in sorted({(x[0],x[1]) for x in fam}):
    I=[i for i,x in enumerate(fam) if (x[0],x[1])==key]; q=holm(np.array([fam[i][6] for i in I])); [fam[i].append(float(v)) for i,v in zip(I,q)]
ctl={}
for name,sets in (("even90","nq"),("next10","nq"),("wbgraph","nq"),("wbcluster","nq"),("pgvector_D","nq")):
    P_=[(m,f"{V}/answers_{m}/bge-small__{sets}__v1__{name}.json",f"{V}/answers_{m}/bge-small__nq__v1__exact.json") for m in MODELS]; P_=[x for x in P_ if os.path.exists(x[1]) and os.path.exists(x[2])]
    if name!="even90": P_=[x for x in P_ if x[0] in ctl.get("even90",{}).get("models",[])]
    if not P_: continue
    A_=[]
    for m,f1_,f0_ in P_: a1,a0=json.load(open(f1_)),json.load(open(f0_)); K_=sorted(map(int,a1)); A_.append([[a1[str(i)]["ok"] for i in K_],[a0[str(i)]["ok"] for i in K_]])
    A_=np.array(A_,float); d=(A_[:,0]-A_[:,1]).mean(0); bt=np.random.default_rng(7).integers(0,len(d),(10000,len(d))); f_=.1 if name=="next10" else 1.0      # next10: a random tenth of the questions loses everything, so the loss counts for one tenth
    ctl[name]={"models":[x[0] for x in P_],"n":len(d),"loss":[100*f_*float(d.mean())]+[100*f_*float(v) for v in np.percentile(d[bt].mean(1),[2.5,97.5])],"per_model":[100*f_*float((a[0]-a[1]).mean()) for a in A_],"acc_exact":100*float(A_[:,1].mean()),"acc_run":100*float(A_[:,0].mean())}
if "even90" in ctl and "next10" in ctl:      # how much more the concentrated loss costs than the even one: difference of the two estimates (2,255 and 1,000 questions), bootstrap over questions
    def per_q(k): return np.array([[(a_[str(i)]["ok"]-c_[str(i)]["ok"]) for i in sorted(map(int,a_))] for a_,c_ in ((json.load(open(f"{V}/answers_{m}/bge-small__nq__v1__{k}.json")),json.load(open(f"{V}/answers_{m}/bge-small__nq__v1__exact.json"))) for m in ctl["even90"]["models"])],float).mean(0)
    e_,x_=per_q("even90"),per_q("next10"); g_=np.random.default_rng(7); bm=100*(e_[g_.integers(0,len(e_),(10000,len(e_)))].mean(1)-.1*x_[g_.integers(0,len(x_),(10000,len(x_)))].mean(1)); ctl["concentrated minus even"]={"models":ctl["even90"]["models"],"points":[100*float(e_.mean()-.1*x_.mean())]+[float(v) for v in np.percentile(bm,[2.5,97.5])],"p (two-sided, bootstrap)":float(2*min((bm<=0).mean(),(bm>=0).mean())),"loss":[0,0,0]}
mg_=[m for m in MODELS if all(os.path.exists(f"{V}/answers_{m}/bge-small__nq__v1__{k}.json") for k in ("wbgraph","wbcluster"))]
if mg_:      # two real indexes with the same average recall: paired difference on the same questions
    J_={(m,k):json.load(open(f"{V}/answers_{m}/bge-small__nq__v1__{k}.json")) for m in mg_ for k in ("wbgraph","wbcluster")}; K_=sorted(map(int,J_[(mg_[0],"wbgraph")])); d=np.array([[J_[(m,"wbcluster")][str(i)]["ok"]-J_[(m,"wbgraph")][str(i)]["ok"] for i in K_] for m in mg_],float); q_=d.mean(0); bt=np.random.default_rng(7).integers(0,len(q_),(10000,len(q_))); bm=100*q_[bt].mean(1)
    ctl["graph minus cluster"]={"models":mg_,"points":[100*float(q_.mean())]+[float(v) for v in np.percentile(bm,[2.5,97.5])],"p (two-sided, bootstrap)":float(2*min((bm<=0).mean(),(bm>=0).mean())),"per_model":[100*float(x.mean()) for x in d],"loss":[0,0,0]}
json.dump({"controls":ctl,"runs":out,"mcnemar_guard_vs_default [emb,qset,engine,model,gained,lost,p,p_holm]":fam},open(f"{V}/final.json","w"),indent=1)
if __name__=="__main__":
    print("controls",json.dumps(ctl))
    for k,r in out.items():
        print(f"{k:28s} recall {r['D']['recall']:.3f} zero {r['D']['zero%']:.2f}->{r['G']['zero%']:.2f} fail {r['D']['fail%']:.2f}->{r['G']['fail%']:.2f} (10%) ->{r['S']['fail%']:.2f} (self {r['S']['share%']}%) auc {r['auc_zero'] and round(r['auc_zero'],3)} {r['auc_fail'] and round(r['auc_fail'],3)} live=mix {r['live guard equals mix of its two searches']:.4f} ms D {r['ms']['D']['mean']} U128 {r['ms']['U128']['mean']} U512 {r['ms']['U512']['mean']} G {r['ms']['G']['mean']}")
        if "answers" in r: a=r["answers"]; print(" "*10,a["models"],"n",a["n"],"exact %.1f"%a["acc_exact"],*(f"{x} "+"/".join(f"{v:.2f}" for v in a[x]) for x in ("loss_D","loss_G","loss_S","loss_U128","loss_U512") if x in a),"rand10 %.2f"%a["random10_loss"],"fail share of loss",a["loss_share_fail%"] and round(a["loss_share_fail%"]))
    print("max p_holm by set:",{k:max(x[7] for x in fam if (x[0],x[1])==k) for k in sorted({(x[0],x[1]) for x in fam})})
