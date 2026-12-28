"""Live test of guard.py on a loaded database: the NQ questions arrive one by one in random order, the threshold comes from the scores seen so far. Usage: guard_live.py <engine> -> results/phaseV/guard_live_<engine>.json"""
import json, os, sys
import numpy as np
from guard import Guard, audit
from vclient import Client
e=sys.argv[1]; B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); Q=np.load(f"{B}/data/qsets/nq__bge-small.npy"); X=np.load(f"{B}/results/phaseT/exact_bge-small.npz")["nq_I"][:,:10]; c=Client(e)
def search(j,effort): ids,s=c.one(Q[j],effort); return [(int(i),s) for i in ids]
g=Guard(search); o=np.random.default_rng(1).permutation(len(Q)); hit=lambda h,j:len({i for i,_ in h}&set(X[j].tolist())); r=np.array([hit(g(int(j)),j) for j in o]); a=audit(search,lambda j:[(int(t),1.0) for t in X[j]],[int(j) for j in o])
out={"engine":e,"default":a,"with guard.py":{"average recall":float(r.mean()/10),"failures":float((r<=5).mean()),"complete misses":float((r==0).mean())},"repeated":g.repeated/g.searches,"yield":g.yield_}; json.dump(out,open(f"{B}/results/phaseV/guard_live_{e}.json","w"),indent=1); print("GUARD_LIVE",json.dumps(out),flush=True); os._exit(0)
