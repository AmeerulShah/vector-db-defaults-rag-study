"""Is there something about the RIGHT passages of the failing questions? Share of the exact top-10 that comes from one Wikipedia page, by outcome group (pgvector default, mean over 3 builds' groups = build 0)."""
import json, os
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
from datasets import load_dataset
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); c=load_dataset("BeIR/nq","corpus",split="corpus"); out={}
def share(T): 
    v,n=np.unique(T,return_counts=True); return n.max()/len(T)
for qn in ("nq","triviaqa","popqa"):
    E=np.load(f"{B}/results/phaseT/exact_bge-small.npz")[f"{qn}_I"][:,:10]; u=np.unique(E); t=c[[int(i) for i in u]]["title"]; tm=dict(zip(u.tolist(),t)); sh=np.array([share([tm[int(i)] for i in r]) for r in E])
    R=np.load(f"{B}/results/phaseT/run_bge-small_M16_efc64_b0.npz")[f"{qn}_ef40_I"]; h=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(R,E)])
    out[qn]={"white-box":{g:[int(m.sum()),round(float(sh[m].mean()),3),round(float(np.median(sh[m])),2),round(100*float((sh[m]>=.7).mean()),1)] for g,m in (("0",h==0),("1-5",(h>0)&(h<=5)),("6-9",(h>5)&(h<10)),("10",h==10))}}
    hi=sh>=.7; out[qn]["fail rate when >=7 of 10 right passages share a page vs not"]=[round(100*float((h[hi]<=5).mean()),2),round(100*float((h[~hi]<=5).mean()),2),round(100*float((h[hi]==0).mean()),2),round(100*float((h[~hi]==0).mean()),2),round(100*float(hi.mean()),1)]
json.dump(out,open(f"{B}/results/phaseS/island.json","w"),indent=1); print(json.dumps(out,indent=1))
