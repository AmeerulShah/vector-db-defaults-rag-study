"""Pocket size for the CLOSEST passage, read from one white-box index, and what it says about OTHER indexes (other builds and the five products have other links).
For every question: start from the ten passages of a search with effort 10, always open the most similar passage that can be reached; PC = passages opened when the least similar step on the way to the closest passage is taken. A search with effort ef returns the closest passage if ef >= PC.
The walk uses the ranks of the 3,000 closest passages; without a path among them it is repeated over the whole graph with the similarities themselves (at most 5,000 passages opened). Nothing is fitted.
Usage: phase_t_closest.py <emb_tag> <question set> -> results/phaseT/closest_<emb>_<set>.json, pockets_closest_b<b>_<emb>_<set>.npz"""
import heapq, json, os, sys
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; V=f"{B}/results/phaseV"; EMB,QN=sys.argv[1],sys.argv[2]; CP={"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(EMB,f"{B}/data/nq__{EMB}/corpus.npy")
TI=np.load(f"{T}/top3000all_{EMB}_{QN}.npy",mmap_mode="r"); Z=np.load(f"{T}/exact_{EMB}.npz"); X=Z[f"{QN}_I"][:,:10]; n,L=TI.shape; INF=10**6; hit=lambda I,J=X:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,J)]); lost=lambda I,J=X:np.array([b[0] not in a for a,b in zip(I,J)])
def pockets(b):
    f=f"{T}/pockets_closest_b{b}_{EMB}_{QN}.npz"
    if os.path.exists(f): return np.load(f)["PC"]
    C=np.load(CP,mmap_mode="r"); QV=np.load(f"{B}/data/qsets/{QN}__{EMB}.npy"); g=np.load(f"{T}/graph_{EMB}_M16_efc64_b{b}.npy",mmap_mode="r"); I0=np.load(f"{T}/run_{EMB}_M16_efc64_b{b}.npz")[f"{QN}_ef10_I"]; rank=np.full(len(g),99999,np.int32); PC=np.full(n,INF); WR=np.full(n,INF); full=0
    for q in range(n):
        ids=np.asarray(TI[q]); rank[ids]=np.arange(1,L+1); s=[int(rank[i]) for i in I0[q] if i>=0 and rank[i]<=L]; seen=set(s); h=list(s); heapq.heapify(h); pops=worst=pos=0
        while h:
            r=heapq.heappop(h); pops+=1
            if r>worst: worst=r; pos=pops
            if r==1: PC[q]=pos; WR[q]=worst; break
            for u in np.asarray(g[ids[r-1]]).tolist():
                if u>=0:
                    k=int(rank[u])
                    if k<=L and k not in seen: seen.add(k); heapq.heappush(h,k)
        rank[ids]=99999
        if PC[q]==INF:
            full+=1; aim=int(X[q][0]); st=[int(i) for i in I0[q] if i>=0]; sm=np.asarray(C[np.array(st)])@QV[q]; seen=set(st); h=[(-float(a),i) for a,i in zip(sm,st)]; heapq.heapify(h); pops=pos=0; low=9.
            while h and pops<5000:
                a,i=heapq.heappop(h); pops+=1
                if -a<low: low=-a; pos=pops
                if i==aim: PC[q]=pos; break
                nb=[int(u) for u in g[i] if u>=0 and int(u) not in seen]
                if nb: seen.update(nb); [heapq.heappush(h,(-float(v),u)) for v,u in zip(np.asarray(C[np.array(nb)])@QV[q],nb)]
    print("build",b,"walks over the whole graph",full,"still without a path",int((PC==INF).sum()),flush=True); np.savez_compressed(f,PC=PC,WR=WR); return PC
def auc(p,q): a=np.concatenate([p,q]).astype(float); u,i,c=np.unique(a,return_inverse=True,return_counts=True); r=(np.cumsum(c)-(c-1)/2)[i]; return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(q)))
P=[pockets(b) for b in range(3)]; W=[np.load(f"{T}/run_{EMB}_M16_efc64_b{b}.npz") for b in range(3)]; out={"n":n,"median pocket":[float(np.median(p)) for p in P]}
o={}
for ef in (20,40,64,100,128,256,512): f=[lost(W[b][f"{QN}_ef{ef}_I"]) for b in range(3)]; o[ef]={"closest lost, observed %":100*float(np.mean(f)),"predicted %":100*float(np.mean([p>ef for p in P])),"agreement %":100*float(np.mean([(p>ef)==x for p,x in zip(P,f)])),"by build, observed %":[100*float(x.mean()) for x in f]}
out["same build"]=o; f0=[lost(W[b][f"{QN}_ef40_I"]) for b in range(3)]; h0=[hit(W[b][f"{QN}_ef40_I"]) for b in range(3)]; out["white-box"]={"recall":float(np.mean(h0)/10),"closest lost %":100*float(np.mean(f0)),"complete miss %":100*float(np.mean([h==0 for h in h0])),"lost again in another build %":100*float(np.mean([(f0[a]&f0[b]).sum()/f0[a].sum() for a in range(3) for b in range(3) if a!=b]))}
sk=[k for k in (f"{QN}_S",) if k in Z.files]; ten=-Z[sk[0]][:,9] if sk else None; one=-Z[sk[0]][:,0] if sk else None
if ten is None and EMB=="bge-small" and QN=="nq": s_=np.load(f"{B}/results/phaseS/exact_top200.npz")["sim"]; ten,one=-s_[:,9],-s_[:,0]
if ten is None: C=np.load(CP,mmap_mode="r"); QV=np.load(f"{B}/data/qsets/{QN}__{EMB}.npy"); sm=np.array([np.asarray(C[np.sort(x)])@q for x,q in zip(X,QV)]); ten,one=-sm.min(1),-sm.max(1)
tg={}
if EMB=="bge-small" and QN=="nq":
    S=np.load(f"{B}/results/phaseS/per_query.npz"); ei=np.load(f"{B}/results/phaseS/exact_top200.npz")["idx"][:,:10]
    for e in ("qdrant","weaviate","chroma","milvus","pgvector"): tg[e]=[(lost(S[f"idx__{e}__{b}-efdef"],ei),hit(S[f"idx__{e}__{b}-efdef"],ei)) for b in ("dflt","dfltrep1","dfltrep2")]
else:
    for e in ("qdrant","weaviate","chroma","milvus","pgvector"):
        p=[f"{V}/{EMB}__{e}__{t}.npz" for t in ("v1","v5")]; tg[e]=[(lost(z[f"{QN}_D_I"]),hit(z[f"{QN}_D_I"])) for z in (np.load(x) for x in p if os.path.exists(x)) if f"{QN}_D_I" in z.files]
cut=[0,10,20,40,80,160,320,10**7]; o={}
for e,Fs in list(tg.items())+[("other white-box builds",None)]:
    if Fs==[]: continue
    pairs=[(P[b],10-h0[b],f0[b],f) for b in range(3) for f,_ in Fs] if Fs else [(P[a],10-h0[a],f0[a],f0[b]) for a in range(3) for b in range(3) if a!=b]; o[e]={"closest lost %":100*float(np.mean([x[3] for x in pairs])),"auc pocket":100*float(np.mean([auc(p[f],p[~f]) for p,_,_,f in pairs])),"auc passages lost in the measured index":100*float(np.mean([auc(m[f],m[~f]) for _,m,_,f in pairs])),"auc tenth score":100*float(np.mean([auc(ten[f],ten[~f]) for _,_,_,f in pairs])),"auc first score":100*float(np.mean([auc(one[f],one[~f]) for _,_,_,f in pairs])),"rate by pocket":[[float(np.mean([((p>cut[i])&(p<=cut[i+1])).sum() for p,_,_,_ in pairs])),100*float(np.mean([f[(p>cut[i])&(p<=cut[i+1])].mean() if ((p>cut[i])&(p<=cut[i+1])).any() else np.nan for p,_,_,f in pairs]))] for i in range(7)],"closest lost in the measured index: also lost here %":100*float(np.mean([f[w].mean() for _,_,w,f in pairs]))}
    print(e,json.dumps({k:([[round(a),round(b,1)] for a,b in v] if isinstance(v,list) else round(v,1)) for k,v in o[e].items()}))
out["transfer"]=o; json.dump(out,open(f"{T}/closest_{EMB}_{QN}.json","w"),indent=1); print(json.dumps(out["same build"]["40"] if "40" in out["same build"] else out["same build"][40]),json.dumps(out["white-box"])); print("CLOSEST_DONE",EMB,QN)
