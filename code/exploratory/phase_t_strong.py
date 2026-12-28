"""Does a stronger graph remove the blind spots? White-box graphs with M16/efC64, M16/efC100, M32/efC200 at the same search efforts; three question sets. -> results/phaseT/strong_index.json"""
import glob, json, os, re
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; out={}
for f in sorted(glob.glob(f"{T}/run_*_M*_efc*_b0.npz")):
    m=re.search(r"run_(.+)_M(\d+)_efc(\d+)_b0",f); X=np.load(f"{T}/exact_{m[1]}.npz"); z=np.load(f); nd=json.load(open(f.replace("run_","meta_")[:-4]+".json")); o={"build_s":nd["build_s"]}
    for q in ("nq","triviaqa","popqa"):
        E=X[f"{q}_I"][:,:10]
        for ef in (40,100,256,512):
            h=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(z[f"{q}_ef{ef}_I"],E)]); o[f"{q}|{ef}"]={"recall":round(float(h.mean()/10),4),"zero%":round(100*float((h==0).mean()),2),"fail%":round(100*float((h<=5).mean()),2),"n_zero":int((h==0).sum()),"ndis":nd["ndis_per_q"][f"{q}_ef{ef}"]}
    out[f"{m[1]}|M{m[2]}|efc{m[3]}"]=o
json.dump(out,open(f"{T}/strong_index.json","w"),indent=1)
for k,o in out.items(): print(k,"build",o["build_s"],"s"); [print("   ",q,v) for q,v in o.items() if q!="build_s"]
