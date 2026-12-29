"""Can the closest passages be reached at all? Breadth-first search over the lowest layer of the white-box index from a hub passage: share of all passages and of the closest passages of blind spots that can be reached. -> results/phaseS/reach.json"""
import json, os
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; out={}; X=np.load(f"{T}/exact_bge-small.npz")["nq_I"][:,:10]
for b in range(3):
    g=np.load(f"{T}/graph_bge-small_M16_efc64_b{b}.npy",mmap_mode="r"); n=len(g); m=json.load(open(f"{T}/meta_bge-small_M16_efc64_b{b}.json")); s=int(m.get("entry_point",m.get("entry",0)) or 0); seen=np.zeros(n,bool); fr=np.array([s]); seen[s]=True; d=0
    while len(fr):
        nb=[]
        for i in range(0,len(fr),200000): a=np.asarray(g[np.sort(fr[i:i+200000])]).ravel(); a=a[a>=0]; a=np.unique(a); a=a[~seen[a]]; seen[a]=True; nb.append(a)
        fr=np.concatenate(nb); d+=1
    I=np.load(f"{T}/run_bge-small_M16_efc64_b{b}.npz")["nq_ef40_I"]; bl=np.array([int(x[0]) not in set(y.tolist()) for x,y in zip(X,I)]); r=seen[X[:,0]]; out[b]={"graph":list(g.shape),"start":s,"steps":d,"passages reached %":100*float(seen.mean()),"closest passage reached, blind spots %":100*float(r[bl].mean()),"closest passage reached, other questions %":100*float(r[~bl].mean()),"blind spots, not reachable":[int((~r[bl]).sum()),int(bl.sum())]}; print(b,json.dumps(out[b]),flush=True)
json.dump(out,open(f"{B}/results/phaseS/reach.json","w"),indent=1); print("REACH_DONE")
