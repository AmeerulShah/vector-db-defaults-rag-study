"""Can the pocket size, read from ONE white-box index, say what happens in OTHER indexes? (A test that can fail: other builds and other products have other links.)
For every question: start from the ten passages of a search with effort 10 in one build, always open the most similar passage that can be reached; P1 / P6 = passages opened when the least similar step on the way to the first / sixth right passage is taken.
The walk uses the ranks of the 3,000 closest passages; when no path exists among them it is repeated over the whole graph with the similarities themselves (at most 5,000 passages opened).
A search with effort ef returns at least one / six right passages if ef >= P1 / P6. EH = that worst rank itself (Escape Hardness). Nothing is fitted. Usage: phase_t_transfer.py [build] [emb_tag] [question set]
(1) same build, other efforts; (2) which questions fail in builds 1 and 2, in the randomly ordered build and in the five products; (3) which effort repairs them in pgvector. -> results/phaseT/transfer.json"""
import heapq, json, os, sys
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=f"{B}/results/phaseT"; EMB=sys.argv[2] if len(sys.argv)>2 else "bge-small"; QN=sys.argv[3] if len(sys.argv)>3 else "nq"; SUF="" if EMB=="bge-small" and QN=="nq" else f"_{EMB}_{QN}"; CP={"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(EMB,f"{B}/data/nq__{EMB}/corpus.npy")
TI=np.load(f"{T}/top3000all_{EMB}_{QN}.npy"); X=np.load(f"{T}/exact_{EMB}.npz")[f"{QN}_I"][:,:10]; n,L=TI.shape; hit=lambda I:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,X)]); INF=10**6
def pockets(b,ef0=10):
    C=np.load(CP,mmap_mode="r"); QV=np.load(f"{B}/data/qsets/{QN}__{EMB}.npy"); full=0
    g=np.load(f"{T}/graph_{EMB}_M16_efc64_b{b}.npy",mmap_mode="r"); I0=np.load(f"{T}/run_{EMB}_M16_efc64_b{b}.npz")[f"{QN}_ef{ef0}_I"]; rank=np.full(len(g),99999,np.int32); P1,P6,E1,E6=[np.full(n,INF) for _ in range(4)]
    for q in range(n):
        ids=TI[q]; rank[ids]=np.arange(1,L+1); s=[int(rank[i]) for i in I0[q] if i>=0 and rank[i]<=L]; seen=set(s); h=list(s); heapq.heapify(h); pops=worst=pos=0; found=0
        while h:
            r=heapq.heappop(h); pops+=1
            if r>worst: worst=r; pos=pops
            if r<=10:
                found+=1
                if found==1: P1[q]=pos; E1[q]=worst
                if found==6: P6[q]=pos; E6[q]=worst; break
            for u in np.asarray(g[ids[r-1]]).tolist():
                if u>=0:
                    k=int(rank[u])
                    if k<=L and k not in seen: seen.add(k); heapq.heappush(h,k)
        rank[ids]=99999
        if P6[q]==INF:                       # no path among the 3,000 closest: walk the whole graph by similarity
            full+=1; right=set(X[q].tolist()); st=[int(i) for i in I0[q] if i>=0]; sm=np.asarray(C[np.array(st)])@QV[q]; seen=set(st); h=[(-float(a),i) for a,i in zip(sm,st)]; heapq.heapify(h); pops=pos=found=0; low=9.; P1[q]=INF
            while h and pops<5000:
                a,i=heapq.heappop(h); pops+=1
                if -a<low: low=-a; pos=pops
                if i in right:
                    found+=1
                    if found==1: P1[q]=pos
                    if found==6: P6[q]=pos; break
                nb=[int(u) for u in g[i] if u>=0 and int(u) not in seen]
                if nb: seen.update(nb); [heapq.heappush(h,(-float(v),u)) for v,u in zip(np.asarray(C[np.array(nb)])@QV[q],nb)]
    print("build",b,"walks over the whole graph",full,"still without a path",int((P6==INF).sum()),flush=True)
    return P1,P6,E1,E6
BD=int(sys.argv[1]) if len(sys.argv)>1 else 0
P1,P6,E1,E6=pockets(BD); np.savez_compressed(f"{T}/pockets_all_b{BD}{SUF}.npz",P1=P1,P6=P6,E1=E1,E6=E6); W=[np.load(f"{T}/run_{EMB}_M16_efc64_b{i}.npz") for i in range(3)]; out={"n":n,"median P1, P6, E1, E6":[float(np.median(x)) for x in (P1,P6,E1,E6)]}
def auc(p,q):
    a=np.concatenate([p,q]).astype(float); u,i,c=np.unique(a,return_inverse=True,return_counts=True); r=(np.cumsum(c)-(c-1)/2)[i]; return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(q)))
spear=lambda a,b:(lambda f:float(np.corrcoef(f(a),f(b))[0,1]))(lambda x:(lambda u,i,c:(np.cumsum(c)-(c-1)/2)[i])(*np.unique(x,return_inverse=True,return_counts=True)))
# (1) same build: failure (fewer than six right passages) at every effort, predicted from P6 or from the worst rank E6
o={}
for ef in (20,40,64,100,128,256,512,1024):
    f=hit(W[BD][f"{QN}_ef{ef}_I"])<=5; o[ef]={"failures observed %":100*float(f.mean()),"predicted by pocket %":100*float((P6>ef).mean()),"agreement pocket %":100*float(((P6>ef)==f).mean()),"failures found by pocket %":100*float((P6>ef)[f].mean()) if f.any() else None,"predicted failures that fail %":100*float(f[P6>ef].mean()),"predicted by worst rank %":100*float((E6>ef).mean()),"agreement worst rank %":100*float(((E6>ef)==f).mean())}
out["same build"]=o
# (2) transfer: who fails elsewhere
f0=hit(W[BD][f"{QN}_ef40_I"])<=5; tg={f"white-box build {i}":hit(W[i][f"{QN}_ef40_I"])<=5 for i in range(3) if i!=BD}
if not SUF:
    S=np.load(f"{B}/results/phaseS/per_query.npz"); tg["white-box, random order"]=hit(np.load(f"{T}/run_shuffled_M16_efc64_b0.npz")["nq_ef40_I"])<=5
    for e in ("pgvector","milvus","chroma","weaviate","qdrant"): tg[e]=np.stack([hit(S[f"idx__{e}__{b}-efdef"])<=5 for b in ("dflt","dfltrep1","dfltrep2")])
else:
    for e in ("pgvector","milvus","chroma","weaviate","qdrant"):
        f=f"{B}/results/phaseV/{EMB}__{e}__v1.npz"
        if os.path.exists(f): tg[e]=hit(np.load(f)[f"{QN}_D_I"])<=5
cut=[0,10,20,40,80,160,320,10**7]; o={}
for k,f in tg.items():
    F=f if f.ndim==2 else f[None]; m=F.mean(0); a=[auc(P6[x],P6[~x]) for x in F]; a0=[auc(f0[x],f0[~x]) for x in F]; ae=[auc(E6[x],E6[~x]) for x in F]; am=[auc(P6[x&f0],P6[~x&f0]) if (x&f0).sum()>5 and (~x&f0).sum()>5 else None for x in F]
    o[k]={"failure % by pocket size P6":{f"{cut[i]+1}-{cut[i+1]}":[int(((P6>cut[i])&(P6<=cut[i+1])).sum()),round(100*float(m[(P6>cut[i])&(P6<=cut[i+1])].mean()),1)] for i in range(len(cut)-1) if ((P6>cut[i])&(P6<=cut[i+1])).any()},"auc pocket":float(np.mean(a)),"auc 'failed in this build'":float(np.mean(a0)),"auc worst rank":float(np.mean(ae)),"among questions that failed in this build: auc pocket for failing again":None if any(x is None for x in am) else float(np.mean(am))}
out["transfer"]=o
# (3) repair in pgvector: smallest effort that brings back at least six right passages, among pgvector's own failures at effort 40 (fresh build v1)
PV=f"{B}/results/phaseV/{EMB}__pgvector__v1.npz"
if not os.path.exists(PV): json.dump(out,open(f"{T}/transfer_b{BD}{SUF}.json","w"),indent=1); print(json.dumps(out["transfer"])[:1500]); print("TRANSFER_DONE without pgvector"); sys.exit()
z=np.load(PV); H={40:hit(z[f"{QN}_D_I"]),128:hit(z[f"{QN}_U128_I"]),256:hit(z[f"{QN}_U256_I"]),512:hit(z[f"{QN}_U512_I"])}; q=np.where(H[40]<=5)[0]; O=np.array([next((e for e in (128,256,512) if H[e][j]>5),1024) for j in q]); r={"n":len(q),"spearman pocket vs effort that repairs":spear(P6[q],O),"spearman worst rank":spear(E6[q],O)}
for e in (128,256,512): ob=O<=e; pr=P6[q]<=e; r[e]={"repaired observed %":100*float(ob.mean()),"predicted %":100*float(pr.mean()),"agreement %":100*float((ob==pr).mean()),"always repaired: agreement %":100*float(ob.mean()),"repaired % if pocket fits / does not fit":[100*float(ob[pr].mean()) if pr.any() else None,100*float(ob[~pr].mean()) if (~pr).any() else None],"n fits / not":[int(pr.sum()),int((~pr).sum())]}
z0=H[40][q]==0; r["complete misses only"]={"n":int(z0.sum())}; O1=np.array([next((e for e in (128,256,512) if H[e][j]>0),1024) for j in q[z0]]); r["complete misses only"]["spearman pocket (first right passage) vs effort"]=spear(P1[q[z0]],O1) if len(set(O1.tolist()))>1 else None
out["repair in pgvector"]=r; json.dump(out,open(f"{T}/transfer_b{BD}{SUF}.json","w"),indent=1); print(json.dumps(out,indent=0)[:7000]); print("TRANSFER_DONE")
