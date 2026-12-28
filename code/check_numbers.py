"""Independent check of the paper: recomputes its main numbers from the raw result lists and answer files with plain loops. Shares no code with paper_numbers3.py. Each printed line names the place in the paper."""
import glob, itertools, json, math, os, statistics as st
import numpy as np
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); S=ROOT+"/results/phaseS/"; T=ROOT+"/results/phaseT/"; V=ROOT+"/results/phaseV/"; OLD=ROOT+"/results/nq/"; PRODUCTS=("qdrant","weaviate","chroma","milvus","pgvector"); MODELS=("qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"); BUILDS=("dflt","dfltrep1","dfltrep2")
def say(where,text): print(f"{where:16s} {text}")
raw=np.load(S+"per_query.npz"); exact=[[int(i) for i in row[:10]] for row in np.load(S+"exact_top200.npz")["idx"]]; n=len(exact); names=[str(q) for q in json.load(open(ROOT+"/data/nq/query_ids.json"))]
def found(returned,truth): got={int(i) for i in returned}; return [t in got for t in truth]
lists={(p,b):raw[f"idx__{p}__{b}-efdef"] for p in PRODUCTS for b in BUILDS}; hits={k:[found(v[q],exact[q]) for q in range(n)] for k,v in lists.items()}; blind={k:[not h[0] for h in v] for k,v in hits.items()}; none={k:[not any(h) for h in v] for k,v in hits.items()}
old=lambda model,run:{q:bool(a["contains"]) for q,a in json.load(open(f"{OLD}answers_{model}/{run}__k10.json")).items()}
truth_answers={m:old(m,"exact__default") for m in MODELS}; asked=[q for q in range(n) if names[q] in truth_answers[MODELS[0]]]
share=lambda flags:100*sum(flags)/len(flags)
for p in PRODUCTS:
    r=st.mean(sum(h)/10 for b in BUILDS for h in hits[p,b]); lost=lost_blind=others=n_others=0; groups={k:[0,0,0] for k in ("all ten lost","closest and others lost","others only lost","none lost")}
    for m in MODELS:
        for b in BUILDS:
            now=old(m,f"{p}__{b}-efdef")
            for q in asked:
                d=truth_answers[m][names[q]]-now[names[q]]; lost+=d
                if blind[p,b][q]: lost_blind+=d
                else: others+=d; n_others+=1
                g=groups["all ten lost" if none[p,b][q] else "closest and others lost" if blind[p,b][q] else "none lost" if all(hits[p,b][q]) else "others only lost"]; g[0]+=1; g[1]+=truth_answers[m][names[q]]; g[2]+=now[names[q]]
    total=len(MODELS)*3*len(asked); deep=[10-sum(h) for b in BUILDS for h in hits[p,b] if not h[0]]; clean=st.mean(share([all(h) for h in hits[p,b]]) for b in BUILDS); say("Table 2",f"{p}: recall {r:.3f}, lose nothing {clean:.0f}%, passages lost per blind spot {st.mean([st.mean(10-sum(h) for h in hits[p,b] if not h[0]) for b in BUILDS]):.1f}, blind spots {st.mean(share(blind[p,b]) for b in BUILDS):.1f}% (builds {min(share(blind[p,b]) for b in BUILDS):.1f} to {max(share(blind[p,b]) for b in BUILDS):.1f}), complete misses {st.mean(share(none[p,b]) for b in BUILDS):.1f}%, answer loss {100*lost/total:.1f}, in blind spots {100*lost_blind/lost:.0f}%, loss of the others {100*others/n_others:.1f}")
    wrong=[0,0]
    for m in MODELS:
        for b in BUILDS:
            now=old(m,f"{p}__{b}-efdef")
            for q in asked:
                if truth_answers[m][names[q]] and not now[names[q]]: wrong[blind[p,b][q]]+=1
    say("Table 2",f"{p}: answers that turn wrong {100*sum(wrong)/total:.1f}% of all, {100*wrong[1]/sum(wrong):.0f}% of them in blind spots")
    if p=="pgvector": a_=[groups[k] for k in ("all ten lost","closest and others lost")]; say("Section 4.1",f"pgvector's blind spots: correct answers {100*sum(x[1] for x in a_)/sum(x[0] for x in a_):.0f}% -> {100*sum(x[2] for x in a_)/sum(x[0] for x in a_):.0f}%")
# answers lost by the number of the first five passages missing
G={}
for p in PRODUCTS:
    for b in BUILDS:
        A=[(truth_answers[m],old(m,f"{p}__{b}-efdef")) for m in MODELS]
        for q in asked:
            five=hits[p,b][q][:5]; G.setdefault((five[0],5-sum(five)),[]).append(100*st.mean(t[names[q]]-a[names[q]] for t,a in A))
for kept in (False,True): say("Fig. 1a",f"closest passage {'returned' if kept else 'missing'}: "+", ".join(f"{k} missing {st.mean(v):.1f} (n={len(v)})" for (c_,k),v in sorted(G.items()) if c_==kept and k)+(f"; together {st.mean(x for (c_,k),v in G.items() if c_ and k for x in v):.1f}" if kept else ""))
again=lambda a,b:[100*sum(x and y for x,y in zip(blind[a,i],blind[b,j]))/sum(blind[a,i]) for i in BUILDS for j in BUILDS if a!=b or i!=j]
for a in PRODUCTS: say("Table 3",f"{a}: "+", ".join(f"{b} {st.mean(again(a,b)):.0f}" for b in PRODUCTS))
ex=[[int(i) for i in row[:10]] for row in np.load(T+"exact_bge-small.npz")["nq_I"]]; questions=json.load(open(ROOT+"/data/qsets/nq.json"))
def new(model,tag,name,qset="nq",emb="bge-small"):
    f=f"{V}answers_{model}/{emb}__{qset}__{tag}__{name}.json"; return {int(k):bool(v["ok"]) for k,v in json.load(open(f)).items()} if os.path.exists(f) else None
v1={p:np.load(f"{V}bge-small__{p}__v1.npz") for p in PRODUCTS}; b1={p:[not found(v1[p]["nq_D_I"][q],ex[q])[0] for q in range(n)] for p in PRODUCTS}; spots=[q for q in range(n) if b1["pgvector"][q] and questions[q]["a"]]
say("Section 4.1",f"pgvector's blind spots ({len(spots)} questions), % correct: "+", ".join(f"{t} {st.mean(100*a[q] for a in A for q in spots):.0f} ({len(A)} models)" for t,k in (("exact","exact"),("closest taken away","nc"),("next best","pgvector_CF"),("returned","pgvector_D")) for A in [[a for a in (new(m,"v1",k) for m in MODELS) if a]] if A))
def lose(p): s=[(ex_,l) for b in BUILDS for q in range(n) if blind[p,b][q] for ex_,l in [(exact[q],{int(i) for i in lists[p,b][q]})]]; return 100*sum(e[1] not in l for e,l in s)/len(s),100*sum(not set(e[:5])&l for e,l in s)/len(s)
say("Section 4.1","pgvector's blind spots that also lose the second closest, all first five: %.0f%%, %.0f%%"%lose("pgvector"))
points=[]      # (share of all passages lost, share of closest passages lost, answer loss) of every configuration, over the questions with a reference answer
def point(L,T_,pairs): h=[found(L[q],T_[q]) for q in asked]; points.append((st.mean(100-10*sum(x) for x in h),st.mean(100*(not x[0]) for x in h),st.mean(100*(e[q]-a[q]) for e,a in pairs for q in e),st.mean(100-20*sum(x[:5]) for x in h),st.mean(100*(sum(x)<2) for x in h)))
index={q:names[q] for q in asked}
for p in PRODUCTS:
    for b in BUILDS: point(lists[p,b],exact,[({q:truth_answers[m][index[q]] for q in asked},{q:o_[index[q]] for q in asked}) for m in MODELS for o_ in [old(m,f"{p}__{b}-efdef")]])
    for tag in ("v1","v3"):
        z=np.load(f"{V}bge-small__{p}__{tag}.npz"); E_={m:new(m,tag,"exact") for m in MODELS}; R_={}
        for k in ("D","EQ","U128","U256","U512"):
            if f"nq_{k}_I" in z.files and all(new(m,tag,f"{p}_{k}") for m in MODELS): R_[k]=[new(m,tag,f"{p}_{k}") for m in MODELS]; point(z[f"nq_{k}_I"],ex,list(zip(E_.values(),R_[k])))
        flag=[bool(x) for x in z["nq_G_F"]] if tag=="v1" else [float(s)<json.load(open(f"{V}bge-small__{p}__v3.json"))["threshold"] for s in z["nq_D_S"]]
        point([z["nq_U512_I"][q] if flag[q] else z["nq_D_I"][q] for q in range(n)],ex,[(e,{q:(u if flag[q] else d)[q] for q in e}) for e,u,d in zip(E_.values(),R_["U512"],R_["D"])])
graph=np.load(T+"run_bge-small_M16_efc64_b0.npz")["nq_ef40_I"]; cluster=np.load(T+"ivf_bge-small_L1638_b0.npz")["nq_p24_I"]
for t,I,k in (("graph",graph,"wbgraph"),("cluster",cluster,"wbcluster")):
    h=[found(I[q],ex[q]) for q in range(n)]; b=[x for x in h if not x[0]]; A=[(new(m,"v1","exact"),new(m,"v1",k)) for m in MODELS if new(m,"v1",k)]; say("Section 4.1",f"{t} index: recall {st.mean(sum(x)/10 for x in h):.2f}, blind spots {100*len(b)/n:.1f}%, of them all first five lost {100*sum(not any(x[:5]) for x in b)/len(b):.0f}%, complete misses {100*sum(not any(x) for x in h)/n:.1f}%, passages lost per blind spot {st.mean(10-sum(x) for x in b):.1f}, answer loss {st.mean(100*(e[q]-a[q]) for e,a in A for q in a):.1f} ({len(A)} models)")
for I,k in ((graph,"wbgraph"),(cluster,"wbcluster")): point(I,ex,[(new(m,"v1","exact"),new(m,"v1",k)) for m in MODELS if new(m,"v1",k)])
for t,j in (("average recall",0),("recall of the first five",3),("recall below 0.2",4),("blind spots",1)): slope=sum(x[j]*x[2] for x in points)/sum(x[j]**2 for x in points); say("Section 4.1",f"{len(points)} configurations, line through the origin on {t}: root mean square error {math.sqrt(st.mean((x[2]-slope*x[j])**2 for x in points)):.2f} points")
for v in ("rand300k","pages300k"): z=np.load(f"{V}x_pgvector__{v}.npz"); h=[found(a,[int(i) for i in t]) for a,t in zip(z["nq_D_I"],z["nq_truth"])]; say("Section 4.3",f"pgvector, {v}: recall {st.mean(sum(x)/10 for x in h):.2f}, blind spots {100*sum(not x[0] for x in h)/n:.0f}%, complete misses {100*sum(not any(x) for x in h)/n:.1f}%")
size=[np.load(f"{T}pockets_closest_b{b}_bge-small_nq.npz")["PC"].tolist() for b in range(3)]
for t,ok in (("at most 10",lambda s:s<=10),("above 320",lambda s:s>320)): say("Fig. 2a",f"pgvector, pocket {t}: {st.mean(100*st.mean(blind['pgvector',b][q] for q in range(n) if ok(s[q])) for s in size for b in BUILDS):.0f}% blind spots")
def smaller(a,b): a,b=sorted(a),sorted(b); import bisect; return st.mean((bisect.bisect_left(b,x)+bisect.bisect_right(b,x))/2/len(b) for x in a)
for p in PRODUCTS: say("Section 4.4",f"{p}: a blind spot has the lower score in {100*(1-st.mean(smaller([s[q] for q in range(n) if blind[p,b][q]],[s[q] for q in range(n) if not blind[p,b][q]]) for b in BUILDS for s in [[float(max(x)) for x in raw[f'sims__{p}__{b}-efdef']]])):.0f}% of the pairs; guard, fourth build: blind spots {share(b1[p]):.1f}% -> {share([not found(v1[p]['nq_G_I'][q],ex[q])[0] for q in range(n)]):.1f}%")
def sign(a,b): k=min(a,b); return min(1,2*sum(math.comb(a+b,i) for i in range(k+1))/2**(a+b)) if a+b else 1
back={}
for p in PRODUCTS:
    z=np.load(f"{V}bge-small__{p}__v3.npz"); meta=json.load(open(f"{V}bge-small__{p}__v3.json")); low=[float(s)<meta["threshold"] for s in z["nq_D_S"]]; L={"default":z["nq_D_I"],"same cost":z["nq_EQ_I"],"512":z["nq_U512_I"]}; L["guard"]=[L["512"][q] if low[q] else L["default"][q] for q in range(n)]; B={k:[not found(v[q],ex[q])[0] for q in range(n)] for k,v in L.items()}; g=sum(a and not b for a,b in zip(B["guard"],B["same cost"])); u=sum(b and not a for a,b in zip(B["guard"],B["same cost"])); loss={}
    for tag,cols in (("v3",("default","guard","same cost","512")),("v1",("default","guard"))):
        flag=low if tag=="v3" else [bool(x) for x in v1[p]["nq_G_F"]]
        for c in cols:
            t=[]
            for m in MODELS: e,d,w,s5=new(m,tag,"exact"),new(m,tag,p+"_D"),new(m,tag,p+"_U512"),new(m,tag,p+"_EQ") if tag=="v3" else None; t+=[100*(e[q]-{"default":d[q],"guard":w[q] if flag[q] else d[q],"same cost":s5[q] if s5 else 0,"512":w[q]}[c]) for q in e]
            loss[tag,c]=st.mean(t)
    say("Table 4",f"{p}: effort {meta['effort at the same cost']}, searches/s "+", ".join(f"{round(meta['used']['per_second'][k],-1):.0f}" for k in ("default","guard","effort","effort 512"))+"; blind spots "+", ".join(f"{share(B[k]):.1f}" for k in ("default","guard","same cost","512"))+f"; answer loss "+", ".join(f"{loss['v3',k]:.1f}" for k in ("default","guard","same cost","512"))+f"; blind only with the guard {g}, only with uniform effort {u}, p={sign(g,u):.2g}"); say("Section 4.4",f"{p}: lost answers recovered over two builds {100*(1-(loss['v1','guard']+loss['v3','guard'])/(loss['v1','default']+loss['v3','default'])):.0f}%")
cells=[]
for emb,qset in (("bge-small","nq"),("bge-small","triviaqa"),("bge-small","popqa"),("marco","marco"),("minilm","nq"),("minilm","triviaqa"),("minilm","popqa")):
    truth=[[int(i) for i in r[:10]] for r in np.load(f"{T}exact_{emb}.npz")[qset+"_I"]]
    for p in PRODUCTS:
        def has(x,key): return os.path.exists(x) and key in np.load(x).files
        opts=[f"{V}{emb}__{p}__{t}.npz" for t in ("v6","v5","v1")]; f=next((x for x in opts if has(x,qset+"_MX_I") or os.path.exists(x[:-4]+"mx.npz")),None) or next((x for x in opts if has(x,qset+"_EQ_I")),None) or opts[-1]
        if not os.path.exists(f): continue
        z=np.load(f); N=len(truth); D,U=z[qset+"_D_I"].tolist(),z[qset+"_U512_I"].tolist(); s,s2=[float(x[0]) for x in z[qset+"_D_S"]],[float(x[0]) for x in z[qset+"_U512_S"]]; use=z[qset+"_cal"].tolist(); half=sorted((q for q in range(N) if use[q]),key=lambda q:s[q]); step=len(half)*.05; own=100
        for b in range(20):
            part=half[int(round(b*step)):int(round((b+1)*step))]
            if sum(s2[q]>s[q]+1e-6 for q in part)/len(part)<.1: own=5*(b+1); break
        limit=float(np.quantile([s[q] for q in half],.10)); h=[found(D[q],truth[q]) for q in range(N)]; bd=[not x[0] for x in h]; bg=[not found(U[q],truth[q])[0] if s[q]<limit else bd[q] for q in range(N)]; line=f"{emb} {qset} {p} ({os.path.basename(f)[-6:-4]}): recall {st.mean(sum(x)/10 for x in h):.2f}, complete misses {100*sum(not any(x) for x in h)/N:.1f}%, blind spots {share(bd):.1f}%, guard {share(bg):.1f}%"
        if qset+"_EQ_I" in z.files: be=[not found(z[qset+"_EQ_I"][q],truth[q])[0] for q in range(N)]; g=sum(a and not b for a,b in zip(bg,be)); u=sum(b and not a for a,b in zip(bg,be)); line+=f", uniform effort at the same cost {share(be):.1f}% (p={sign(g,u):.2g})"; cells.append([emb,qset,p,share(bd),share(bg),share(be),sign(g,u),None])
        w=z if qset+"_MX_I" in z.files else np.load(f[:-4]+"mx.npz") if os.path.exists(f[:-4]+"mx.npz") else None
        if w is not None and qset+"_EQ_I" in z.files:
            nm=[float(x[0]) for x in z[qset+"_EQ_S"]]; base,sm=w[qset+"_MX_I"].tolist(),[float(x[0]) for x in w[qset+"_MX_S"]]; low_=float(np.quantile([sm[q] for q in range(N) if use[q]],.05)); bm=[not found(U[q] if sm[q]<low_ else base[q],truth[q])[0] for q in range(N)]; cells[-1][7]=share(bm); cells[-1].append({"guard":share([not s[q]<limit and s2[q]>s[q]+1e-6 for q in range(N)]),"uniform":share([s2[q]>nm[q]+1e-6 for q in range(N)]),"mix":share([not sm[q]<low_ and s2[q]>sm[q]+1e-6 for q in range(N)])}); line+=f", mix {share(bm):.1f}%, uniform effort 512 {share([not found(U[q],truth[q])[0] for q in range(N)]):.1f}%"
        caught=sum(s2[q]>s[q]+1e-6 and bd[q] for q in range(N)); false=sum(s2[q]>s[q]+1e-6 and not bd[q] for q in range(N)); line+=f", second search with effort 512 exposes {100*caught/sum(bd):.0f}% of them ({false} false alarms), a blind spot has the lower score in {100*(1-st.mean(smaller([s[q] for q in range(N) if bd[q]],[s[q] for q in range(N) if not bd[q]]) for _ in (0,))):.0f}%"
        say("Table 5",line+f", share chosen {own}%")
for title,C in (("first embedding model",[c for c in cells if c[0]!="minilm"]),("second embedding model",[c for c in cells if c[0]=="minilm"])):
    if not C: continue
    order=sorted(range(len(C)),key=lambda i:C[i][6]); top=0; adj={}
    for r,i in enumerate(order): top=max(top,(len(C)-r)*C[i][6]); adj[i]=min(1,top)
    say("Section 4.5",f"{title}, {len(C)} comparisons, Holm: guard better "+(", ".join(f"{c[2]} {c[1]}" for i,c in enumerate(C) if adj[i]<.05 and c[4]<c[5]) or "never")+"; uniform effort better "+(", ".join(f"{c[2]} {c[1]}" for i,c in enumerate(C) if adj[i]<.05 and c[4]>c[5]) or "never"))
    for k in dict.fromkeys(c[1] for c in C): r=[100*(1-c[4]/c[3]) for c in C if c[1]==k]; say("Section 4.5",f"{title}, {k}: the guard removes {min(r):.0f}% to {max(r):.0f}% of the blind spots")
    for k in PRODUCTS:
        r=[100*(1-c[5]/c[3]) for c in C if c[2]==k]
        if r: say("Section 4.5",f"{title}, {k}: the uniform effort of the same cost removes {min(r):.0f}% to {max(r):.0f}%")
    d=[(c[7]-min(c[4],c[5]),c[1],c[2]) for c in C if c[7] is not None]; full=[c for c in C if len(c)>8]; best=lambda t: min(t,key=t.get)
    if full:
        two=sum((c[4] if c[8]["guard"]<=c[8]["uniform"] else c[5])==min(c[4],c[5]) for c in full); three=sum({"guard":c[4],"uniform":c[5],"mix":c[7]}[best(c[8])]==min(c[4],c[5],c[7]) for c in full)
        say("Section 4.5",f"{title}: with all questions, the test without correct results chooses the better of guard and uniform effort in {two} and the best of all three repairs in {three} of {len(full)} cases")
    if d: say("Section 4.5",f"{title}: the mix is behind the better one by at most {max([x for x in d if x[1]!='popqa'] or [(0,)])[0]:.2f} points on the other sets and {max([x for x in d if x[1]=='popqa'] or [(0,)])[0]:.2f} on PopQA")
five=[m for m in MODELS if all(new(m,"v1",k,s_) for s_ in ("triviaqa","popqa") for k in ["exact"]+[f"{p}_{x}" for p in PRODUCTS for x in ("D","U512")])]
def mean_of(tag,k,s_): A=[new(m,tag,k,s_) for m in five]; return {q:st.mean(a[q] for a in A) for q in A[0]}
for qset in ("triviaqa","popqa"):
    truth=[[int(i) for i in r[:10]] for r in np.load(T+"exact_bge-small.npz")[qset+"_I"]]; kept=[]; cloud=[]
    for tag in ("v1","v5") if len(five)==1 else ("v1",):
        e=mean_of(tag,"exact",qset)
        for p in PRODUCTS:
            f=f"{V}bge-small__{p}__{tag}.npz"
            if not os.path.exists(f) or not new(five[0],tag,p+"_U512",qset): continue
            z=np.load(f); D,U=z[qset+"_D_I"].tolist(),z[qset+"_U512_I"].tolist(); a=mean_of(tag,p+"_D",qset); u=mean_of(tag,p+"_U512",qset); h={q:found(D[q],truth[q]) for q in e}; loss={q:100*(e[q]-a[q]) for q in e}
            kept+=[loss[q] for q in e if h[q][0] and not all(h[q][:5])]; s=[float(x[0]) for x in z[qset+"_D_S"]]; s2=[float(x[0]) for x in z[qset+"_U512_S"]]; use=z[qset+"_cal"].tolist(); half=sorted((q for q in range(len(s)) if use[q]),key=lambda q:s[q]); step=len(half)*.05; own=100
            for b in range(20):
                part=half[int(round(b*step)):int(round((b+1)*step))]
                if sum(s2[q]>s[q]+1e-6 for q in part)/len(part)<.1: own=5*(b+1); break
            if tag=="v1": say("Section 4.5",f"{qset} {p}: answer loss {st.mean(loss.values()):.1f} points ({len(e)} questions, {len(five)} models), of it in blind spots {100*sum(v for q,v in loss.items() if not h[q][0])/sum(loss.values()):.0f}%")
            half=[s[q] for q in half]; parts=[(D,a,None),(U,u,None),(None,None,10),(None,None,own)]+([(z[qset+"_EQ_I"].tolist(),mean_of(tag,p+"_EQ",qset),None)] if tag=="v5" else [])
            for L,w,cut in parts:
                if cut: line_=float(np.quantile(half,cut/100)); L=[U[q] if s[q]<=line_ or cut==100 else D[q] for q in range(len(s))]; w={q:(u if s[q]<=line_ or cut==100 else a)[q] for q in e}
                g=[found(L[q],truth[q]) for q in e]; cloud.append((st.mean(100-10*sum(x) for x in g),st.mean(100*(not x[0]) for x in g),st.mean(100*(e[q]-w[q]) for q in e),st.mean(100-20*sum(x[:5]) for x in g),st.mean(100*(sum(x)<2) for x in g)))
    say("Section 4.5",f"{qset}: closest passage returned, another of the first five missing: {st.mean(kept):.1f} points (n={len(kept)})")
    for t,j in (("average recall",0),("recall of the first five",3),("recall below 0.2",4),("blind spots",1)): slope=sum(x[j]*x[2] for x in cloud)/sum(x[j]**2 for x in cloud); say("Section 4.1",f"{qset}, {len(cloud)} configurations, line on {t}: root mean square error {math.sqrt(st.mean((x[2]-slope*x[j])**2 for x in cloud)):.2f} points")
words=np.load(V+"kw_all.npz")["I"]; by_words=[exact[q][0] in {int(i) for i in words[q]} for q in range(n)]
say("Section 4.4","keyword search returns the closest passage, % of the blind spots: "+", ".join(f"{p} {st.mean(100*st.mean(by_words[q] for q in range(n) if blind[p,b][q]) for b in BUILDS):.0f}" for p in PRODUCTS)+f"; of all questions {share(by_words):.0f}")
if os.path.exists(T+"top3000all_bge-small_nq.npy"):
    near=np.load(T+"top3000all_bge-small_nq.npy",mmap_mode="r"); stops=[]
    for b in range(3):
        z=np.load(f"{T}run_bge-small_M16_efc64_b{b}.npz")["nq_ef40_I"]
        for q in range(n):
            got={int(i) for i in z[q]}
            if not got & set(ex[q]): stops.append(next((r+1 for r,i in enumerate(near[q].tolist()) if i in got),3001))
    say("Section 4.3",f"complete misses of the white-box index: the best returned passage is number {st.median(stops):.0f} in the collection ({len(stops)} cases)")
print("CHECK_DONE")
