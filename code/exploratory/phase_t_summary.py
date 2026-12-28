"""Phase T summary: failures, persistence, outside signal and guard value on the white-box index, for three question sets."""
import json, os, sys, glob
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseT"; tag=sys.argv[1] if len(sys.argv)>1 else "bge-small"
X=np.load(f"{O}/exact_{tag}.npz"); runs=sorted(glob.glob(f"{O}/run_{tag}_*.npz"))
def auc(s,y):
    r=np.argsort(np.argsort(s,kind="stable"),kind="stable")+1.0; a=y.sum(); return round(float((r[y].sum()-a*(a+1)/2)/(a*(len(y)-a))),3) if 0<a<len(y) else None
R={os.path.basename(f)[4:-4]:np.load(f) for f in runs}; out={}
for qn in ("nq","triviaqa","popqa"):
    T=X[f"{qn}_I"][:,:10]; ES=X[f"{qn}_S"]; n=len(T); rec=lambda I:np.array([len(set(a)&set(b))/10 for a,b in zip(I,T)]); print("\n==",qn,n,"exact best score median %.3f"%np.median(ES[:,0])); out[qn]={}
    for nm,r in R.items():
        for ef in (40,100):
            I,S=r[f"{qn}_ef{ef}_I"],r[f"{qn}_ef{ef}_S"]; v=rec(I); f=v<=.5; z=v==0; s=S.max(1); h=rec(r[f"{qn}_ef512_I"]); o={"recall":round(float(v.mean()),4),"zero%":round(100*float(z.mean()),2),"le50%":round(100*float(f.mean()),2),"auc best->le50":auc(-s,f),"auc best->zero":auc(-s,z)}
            for p in (5,10,15): 
                fl=s<=np.quantile(s,p/100); w=np.where(fl,h,v); o[f"guard{p}: recall|le50%|zero%"]=(round(float(w.mean()),4),round(100*float((w<=.5).mean()),2),round(100*float((w==0).mean()),2))
            out[qn][f"{nm}@{ef}"]=o; print(nm,"ef",ef,o)
    b=[k for k in R if "_M16_efc64_b" in k]
    if len(b)>1:
        F=[rec(R[k][f"{qn}_ef40_I"])<=.5 for k in b]; a=np.logical_and.reduce(F); e=np.prod([x.mean() for x in F])*n; out[qn]["persist"]={"builds":len(b),"fail_each":[int(x.sum()) for x in F],"fail_all":int(a.sum()),"expected_if_random":round(float(e),2)}; print("PERSIST",out[qn]["persist"])
json.dump(out,open(f"{O}/summary_{tag}.json","w"),indent=1)
