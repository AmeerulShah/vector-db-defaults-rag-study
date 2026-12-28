"""Do graph failures and cluster-index failures hit the same questions? Compares the white-box graph index (3 builds, ef 40) with a cluster index (IVF) at the probe count whose recall is closest, per question set,
and the five products (NQ). Merge = union of the two lists, ten best by score. -> results/phaseT/ivf_summary.json"""
import glob, json, os, re, sys
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; out={}
def merge(I1,S1,I2,S2):
    R=np.zeros((len(I1),10),np.int64)
    for q in range(len(I1)):
        d=dict(zip(I1[q].tolist(),S1[q].tolist())); d.update(zip(I2[q].tolist(),S2[q].tolist())); d.pop(-1,None); t=sorted(d,key=lambda i:-d[i])[:10]; R[q]=t+[-1]*(10-len(t))
    return R
for tag in ("bge-small","minilm"):
    fs=sorted(glob.glob(f"{T}/ivf_{tag}_L*_b*.npz")); gs=sorted(glob.glob(f"{T}/run_{tag}_M16_efc64_b*.npz"))
    if not fs or not gs: continue
    X=np.load(f"{T}/exact_{tag}.npz"); iv=[np.load(f) for f in fs]; hn=[np.load(g) for g in gs]; mi=json.load(open(fs[0][:-4]+".json"))["ndis_per_q"]; mh=json.load(open(gs[0].replace("run_","meta_")[:-4]+".json"))["ndis_per_q"]
    for qn in ("nq","triviaqa","popqa"):
        E=X[f"{qn}_I"][:,:10]; n=len(E); rec=lambda I:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,E)]); hs=[rec(h[f"{qn}_ef40_I"]) for h in hn]; ps=sorted({int(re.search(r"_p(\d+)_I",k)[1]) for k in iv[0].files if k.startswith(qn+"_p") and k.endswith("_I")}); sw={p:rec(iv[0][f"{qn}_p{p}_I"]) for p in ps}
        p=min(ps,key=lambda p:abs(sw[p].mean()-hs[0].mean())); vs=[rec(v[f"{qn}_p{p}_I"]) for v in iv]; fh=[h<=5 for h in hs]; fv=[v<=5 for v in vs]; zh=[h==0 for h in hs]; zv=[v==0 for v in vs]
        r={"probes":p,"recall graph":float(hs[0].mean()/10),"recall cluster":float(vs[0].mean()/10),"complete miss % graph, cluster":[100*float(zh[0].mean()),100*float(zv[0].mean())],"failure % graph, cluster":[100*float(fh[0].mean()),100*float(fv[0].mean())],"distance computations graph, cluster":[mh[f"{qn}_ef40"],mi[f"{qn}_p{p}"]],
           "graph failures failing again in a rebuilt graph %":100*float((fh[0]&fh[1]).sum()/fh[0].sum()) if len(fh)>1 else None,"graph failures failing in cluster index %":100*float((fh[0]&fv[0]).sum()/fh[0].sum()),"cluster failures failing in graph %":100*float((fh[0]&fv[0]).sum()/fv[0].sum()),
           "graph complete misses that are failures in cluster index %":100*float((zh[0]&fv[0]).sum()/max(1,zh[0].sum())),"graph complete misses that are complete misses in cluster index %":100*float((zh[0]&zv[0]).sum()/max(1,zh[0].sum())),"cluster failures failing again in a rebuilt cluster index %":100*float((fv[0]&fv[1]).sum()/fv[0].sum()) if len(fv)>1 else None,
           "sweep: probes -> recall, zero %, fail %":{str(k):[round(float(v.mean()/10),3),round(100*float((v==0).mean()),2),round(100*float((v<=5).mean()),2)] for k,v in sw.items()}}
        g=hn[0]; a=(g[f"{qn}_ef40_I"],g[f"{qn}_ef40_S"]); st=lambda I:(lambda h:[int((h<=5).sum()),int((h==0).sum()),round(float(h.mean()/10),4)])(rec(I)); r["failures left (n, complete, recall): one graph"]=st(a[0])
        if len(hn)>1: r["two graphs merged"]=st(merge(*a,hn[1][f"{qn}_ef40_I"],hn[1][f"{qn}_ef40_S"]))
        r["graph + cluster merged"]=st(merge(*a,iv[0][f"{qn}_p{p}_I"],iv[0][f"{qn}_p{p}_S"])); r["graph with effort 80-100 instead"]=st(g[f"{qn}_ef100_I"]); r["expected failures left if independent (graph+cluster)"]=float(fh[0].mean()*fv[0].mean()*n)
        out[f"{tag}|{qn}"]=r
    if tag=="bge-small":
        P=np.load(f"{B}/results/phaseS/per_query.npz"); ei=np.load(f"{B}/results/phaseS/exact_top200.npz")["idx"][:,:10]; h2=lambda I:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,ei)]); p=out["bge-small|nq"]["probes"]; v=h2(iv[0][f"nq_p{p}_I"]); out["products"]={}
        for e in ("qdrant","weaviate","chroma","pgvector","milvus"):
            I=P[f"idx__{e}__dflt-efdef"]; S=P[f"sims__{e}__dflt-efdef"]; h=h2(I); m=h2(merge(I,S,iv[0][f"nq_p{p}_I"],iv[0][f"nq_p{p}_S"])); out["products"][e]={"failures":int((h<=5).sum()),"also fail in cluster index %":100*float(((h<=5)&(v<=5)).sum()/(h<=5).sum()),"left after merging with cluster index":int((m<=5).sum()),"complete misses":int((h==0).sum()),"complete misses also failing in cluster index %":100*float(((h==0)&(v<=5)).sum()/max(1,(h==0).sum()))}
json.dump(out,open(f"{T}/ivf_summary.json","w"),indent=1); print(json.dumps(out,indent=1))
