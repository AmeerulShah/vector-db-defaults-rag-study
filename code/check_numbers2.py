"""Second part of the independent check (see check_numbers.py): plain loops over the raw result lists and answer files, no code shared with the analysis scripts. Each printed line names the place in the paper."""
import json, math, os, random, statistics as st
import numpy as np
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); T=ROOT+"/results/phaseT/"; V=ROOT+"/results/phaseV/"; S=ROOT+"/results/phaseS/"; OLD=ROOT+"/results/nq/"; PRODUCTS=("qdrant","weaviate","chroma","milvus","pgvector"); MODELS=("qwen25-3b","qwen25-7b","llama32-3b","phi4-mini"); BUILDS=("dflt","dfltrep1","dfltrep2")
def say(where,text): print(f"{where:12s} {text}",flush=True)
truth={}
def closest(emb,qset):
    if (emb,qset) not in truth: truth[emb,qset]=[[int(i) for i in r[:10]] for r in np.load(f"{T}exact_{emb}.npz")[qset+"_I"]]
    return truth[emb,qset]
column=lambda a:[float(x) for x in (a[:,0] if a.ndim==2 else a)]
def lowest(values,part): v=sorted(values); x=(len(v)-1)*part; k=int(x); return v[k]+(v[min(k+1,len(v)-1)]-v[k])*(x-k)      # quantile with linear interpolation
def missed(lists,t): return [t[q][0] not in {int(i) for i in lists[q]} for q in range(len(t))]
def pct(flags): flags=list(flags); return 100*sum(flags)/len(flags)
# 1. more effort never returns a worse best passage
pairs=worse=0
for f in sorted(os.listdir(V)):
    if f.endswith(".npz") and "pilot" not in f and not f.startswith("kw"):
        z=np.load(V+f); sets={k[:-7] for k in z.files if k.endswith("_U512_S")}
        for q in sets:
            best=column(z[q+"_U512_S"])
            for k in ("D","EQ","MX","U128","U256"):
                if f"{q}_{k}_S" in z.files:
                    for a,b in zip(column(z[f"{q}_{k}_S"]),best): pairs+=1; worse+=a>b+1e-6
say("Section 4.4",f"{pairs:,} pairs of searches with less and with effort 512: the second has a worse best passage in {worse}")
# 2. the cells of Table 5: average recall, answerable questions, choice of the repair on 1,000 questions judged on the others
SETS=(("bge-small","nq"),("marco","marco"),("bge-small","triviaqa"),("bge-small","popqa"),("minilm","nq"),("minilm","triviaqa"),("minilm","popqa")); held={}; answerable={q:set(json.load(open(f"{ROOT}/data/qsets/{q}__bge-small_answerable.json"))) for q in ("triviaqa","popqa")}
for emb,qset in SETS:
    t=closest(emb,qset); N=len(t)
    for p in PRODUCTS:
        f=next((x for x in (f"{V}{emb}__{p}__{tag}.npz" for tag in ("v6","v5","v1")) if os.path.exists(x) and qset+"_EQ_I" in np.load(x).files and (qset+"_MX_I" in np.load(x).files or os.path.exists(x[:-4]+"mx.npz") or emb=="minilm")),None)
        if not f: continue
        z=np.load(f); d,e,u=[column(z[f"{qset}_{k}_S"]) for k in ("D","EQ","U512")]; md,me,mu=[missed(z[f"{qset}_{k}_I"],t) for k in ("D","EQ","U512")]; use=z[qset+"_cal"]; cut=lowest([d[q] for q in range(N) if use[q]],.10); mg=[mu[q] if d[q]<cut else md[q] for q in range(N)]
        text=f"{emb} {qset} {p}: average recall {st.mean(sum(i in {int(x) for x in row} for i in t[q])/10 for q,row in enumerate(z[qset+'_D_I'])):.2f}, default {pct(md):.1f}, guard {pct(mg):.1f}, uniform effort {pct(me):.1f}, 512 {pct(mu):.1f}"
        if qset in answerable and emb=="bge-small": A=answerable[qset]; text+=f"; {len(A)} answerable questions: default {pct(md[q] for q in A):.1f}, guard {pct(mg[q] for q in A):.1f}, uniform effort {pct(me[q] for q in A):.1f}"
        rnd=random.Random(11); loss=[]; g_=[]; u_=[]
        for _ in range(300):
            sample=set(rnd.sample(range(N),1000)); c=lowest([d[q] for q in sample],.10); seen_g=sum(u[q]>d[q]+1e-6 and not d[q]<c for q in sample) if False else sum(column_u>d[q]+1e-6 and d[q]>=c for q in sample for column_u in (u[q],)); seen_e=sum(u[q]>e[q]+1e-6 for q in sample); rest=[q for q in range(N) if q not in sample]; rg=100*sum(mu[q] if d[q]<c else md[q] for q in rest)/len(rest); re_=100*sum(me[q] for q in rest)/len(rest); chosen=rg if seen_g<seen_e else re_ if seen_e<seen_g else (rg+re_)/2; loss.append(chosen-min(rg,re_)); g_.append(rg-min(rg,re_)); u_.append(re_-min(rg,re_))
        held[emb,qset,p]=(st.mean(loss),st.mean(g_),st.mean(u_)); say("Table 5",text+f"; chosen on 1,000, judged on the others: {held[emb,qset,p][0]:.2f} points behind the better repair")
for name,C in (("first embedding model",[v for k,v in held.items() if k[0]!="minilm"]),("second embedding model",[v for k,v in held.items() if k[0]=="minilm"])):
    if C: say("Section 4.5",f"{name}, {len(C)} cases, points behind the better repair, mean (largest): choice on 1,000 questions {st.mean(c[0] for c in C):.2f} ({max(c[0] for c in C):.2f}), always the guard {st.mean(c[1] for c in C):.1f} ({max(c[1] for c in C):.1f}), always the uniform effort {st.mean(c[2] for c in C):.1f} ({max(c[2] for c in C):.1f})")
# 3. other shares of repeats, PopQA in pgvector
runs=json.load(open(V+"load_bge-small__pgvector__v2.json"))["runs"]; ms={k:1000/runs["16|"+k]["per_second"] for k in ("D","G","U128","U256","U512")}; z=np.load(V+"bge-small__pgvector__v1.npz"); t=closest("bge-small","popqa"); m={k:missed(z[f"popqa_{k}_I"],t) for k in ("D","U128","U256","U512")}; d=column(z["popqa_D_S"]); use=z["popqa_cal"]; steps=[(ms["D"],40,pct(m["D"])),(ms["U128"],128,pct(m["U128"])),(ms["U256"],256,pct(m["U256"])),(ms["U512"],512,pct(m["U512"]))]; one=(ms["G"]-ms["D"])/(runs["16|G"]["repeated%"]/100)
def at(cost):
    for (c0,e0,b0),(c1,e1,b1) in zip(steps,steps[1:]):
        if c0<=cost<=c1: w=(cost-c0)/(c1-c0); return b0+w*(b1-b0)
for share in (.20,.40):
    cut=lowest([d[q] for q in range(3000) if use[q]],share); rep=[x<cut for x in d]; say("Section 4.5",f"PopQA in pgvector, {pct(rep):.0f}% repeated: guard {pct(m['U512'][q] if rep[q] else m['D'][q] for q in range(3000)):.1f}%, uniform effort of about the same cost {at(ms['D']+sum(rep)/3000*one):.1f}% (repeat at its measured cost), {at(ms['D']+sum(rep)/3000*ms['U512']):.1f}% (repeat at the cost of one search with effort 512)")
# 4. blind spots without any passages
nq=json.load(open(ROOT+"/data/qsets/nq.json")); t=closest("bge-small","nq"); b1=missed(np.load(V+"bge-small__pgvector__v1.npz")["nq_D_I"],t); spots=[q for q in range(len(t)) if b1[q] and nq[q]["a"]]
def right(model,name): a=json.load(open(f"{V}answers_{model}/bge-small__nq__v1__{name}.json")); return st.mean(100*a[str(q)]["ok"] for q in spots)
if os.path.exists(V+"answers_phi4-mini/bge-small__nq__v1__closed.json"): say("Section 4.1",f"{len(spots)} blind spots, % correct: returned passages {st.mean(right(x,'pgvector_D') for x in MODELS):.0f}, no passages {st.mean(right(x,'closed') for x in MODELS):.0f}")
# 5. pgvector after loading in a random order; time of one exact search
z=np.load(V+"x_pgvector__shuffled.npz"); s=missed(z["nq_D_I"],t); raw=np.load(S+"per_query.npz"); ex=[[int(i) for i in r[:10]] for r in np.load(S+"exact_top200.npz")["idx"]]; again=[]
for lists in [raw[f"idx__pgvector__{b}-efdef"] for b in BUILDS]+[np.load(V+"bge-small__pgvector__v1.npz")["nq_D_I"]]: o=missed(lists,ex); again.append(100*sum(a and b for a,b in zip(o,s))/sum(o))
lat=json.load(open(V+"lat_bge-small__pgvector__v2.json")); say("Section 4.2",f"pgvector, random order: {pct(s):.1f}% blind spots, {st.mean(again):.0f}% of the old ones return"); say("Section 4.4",f"pgvector, one client: exact search {lat['exact_ms']['median']/1000:.1f} s, effort 512 {st.mean(r['U512']['p50'] for r in lat['rounds']):.0f} ms (medians)")
# 6. denser graph
g={k:json.load(open(f"{V}bge-small__pgvector__{k}.json")) for k in ("b16","d32")}; r={}
for k in g:
    z=np.load(f"{V}bge-small__pgvector__{k}.npz"); d=column(z["nq_D_S"]); a,b,c=[missed(z[f"nq_{x}_I"],t) for x in ("D","EQ","U512")]; ps=g[k]["used"]["per_second"]; r[k]={"default":(ps["default"],pct(a)),"guard":(ps["guard"],pct(c[q] if d[q]<g[k]["threshold"] else a[q] for q in range(len(t)))),"uniform effort":(ps["effort"],pct(b))}; say("Section 4.4",f"pgvector {k}: "+", ".join(f"{n_} {x[1]:.1f}% at {x[0]:.0f}/s" for n_,x in r[k].items()))
(r0,y0),(r1,y1)=r["d32"]["default"],r["d32"]["uniform effort"]; w=(1/r["b16"]["guard"][0]-1/r0)/(1/r1-1/r0); say("Section 4.4",f"denser graph at the rate of the guard on the default graph: {y0+w*(y1-y0):.1f}%")
# 7. other signals and questions from other fields
z=np.load(V+"bge-small__pgvector__v1.npz"); use=z["nq_cal"]; gap=[float(a[0])-float(a[9]) for a in z["nq_D_S"]]; cut=lowest([gap[q] for q in range(len(t)) if use[q]],.10); u=missed(z["nq_U512_I"],t); say("Section 4.4",f"smallest gap between first and tenth score instead of the lowest score: {pct(u[q] if gap[q]<=cut else b1[q] for q in range(len(t))):.1f}% blind spots left")
z=np.load(V+"x_pgvector__shuffled.npz"); own,other=column(z["nq_D_S"]),column(z["oos_D_S"]); u=missed(z["nq_U512_I"],t); res=[]
for seed in range(100):
    rnd=random.Random(seed); al=[(x,q) for q,x in enumerate(own)]+[(x,-1) for x in other]; rnd.shuffle(al); half=al[:len(al)//2]; rest=al; cut=lowest([x for x,_ in half],.10); rep=[(x,q) for x,q in rest if x<=cut]; mine=[(x,q) for x,q in rest if q>=0]; res.append((100*sum(q<0 for _,q in rest)/len(rest),100*sum(q<0 for _,q in rep)/len(rep),pct(s[q] for _,q in mine),pct(u[q] if x<=cut else s[q] for x,q in mine)))
say("Section 4.4","questions from other fields: %.0f%% of all searches, %.0f%% of the repeated ones; blind spots of the NQ questions %.1f%% -> %.1f%%"%tuple(st.mean(x[k] for x in res) for k in range(4)))
# 8. relevance labels, similarity of the tenth passage, cluster index
labels=json.load(open(ROOT+"/data/nq/qrels.json")); names=[str(q) for q in json.load(open(ROOT+"/data/nq/query_ids.json"))]; where={d:i for i,d in enumerate(json.load(open(ROOT+"/data/nq/corpus_ids.json")))}; gold=[{where[d] for d in labels[k] if d in where} for k in names]; e_=p_=c_=0
for b in BUILDS:
    L=raw[f"idx__pgvector__{b}-efdef"]
    for q in range(len(ex)):
        if ex[q][0] not in {int(i) for i in L[q]}: c_+=1; e_+=bool(gold[q]&set(ex[q])); p_+=bool(gold[q]&{int(i) for i in L[q]})
say("Section 4.1",f"pgvector's blind spots with a labeled passage: exact search {100*e_/c_:.0f}%, pgvector {100*p_/c_:.0f}%")
tenth=[float(x[9]) for x in np.load(S+"exact_top200.npz")["sim"]]; import bisect
clus=missed(np.load(T+"ivf_bge-small_L1638_b0.npz")["nq_p24_I"],t); text=[]
for p in PRODUCTS:
    a,sh=[],[]
    for b in BUILDS:
        o=missed(raw[f"idx__{p}__{b}-efdef"],ex); no=sorted(tenth[q] for q in range(len(ex)) if not o[q]); a.append(st.mean(1-(bisect.bisect_left(no,tenth[q])+bisect.bisect_right(no,tenth[q]))/2/len(no) for q in range(len(ex)) if o[q])); sh.append(100*sum(x and y for x,y in zip(o,clus))/sum(o))
    text.append(f"{p} {100*st.mean(a):.0f}% / {st.mean(sh):.0f}%")
say("Section 4.3","tenth passage less similar for a blind spot / blind spots shared with the cluster index: "+", ".join(text)+f"; cluster index, any question {pct(clus):.1f}%")
lostall={p:set() for p in PRODUCTS}
for p in PRODUCTS:
    for b in BUILDS:
        L=raw[f"idx__{p}__{b}-efdef"]
        for q in range(len(ex)):
            if not {int(i) for i in L[q]}&set(ex[q]): lostall[p].add(q)
say("Section 4.3",f"questions for which two or more products lose all ten: {sum(sum(q in lostall[p] for p in PRODUCTS)>1 for q in range(len(ex)))}")
# 9. what the samples predict; where failed searches stop
old=lambda model,run:{q:bool(x["contains"]) for q,x in json.load(open(f"{OLD}answers_{model}/{run}__k10.json")).items()}; base={m_:old(m_,"exact__default") for m_ in MODELS}; asked=[q for q in range(len(ex)) if names[q] in base[MODELS[0]]]
def pattern(returned,right): got={int(i) for i in returned}; five=[x in got for x in right[:5]]; return (five[0],5-sum(five))
G={}; real=[]
for p in PRODUCTS:
    for b in BUILDS:
        L=raw[f"idx__{p}__{b}-efdef"]; A=[old(m_,f"{p}__{b}-efdef") for m_ in MODELS]
        for q in asked:
            x=100*st.mean(base[m_][names[q]]-a[names[q]] for m_,a in zip(MODELS,A)); k=pattern(L[q],ex[q])
            if k[1]: G.setdefault(k,[]).append(x)
            if p=="pgvector": real.append(x)
G={k:st.mean(v) for k,v in G.items()}; guess=lambda L,R:st.mean(G.get(pattern(L[q],R[q]),0) for q in asked); full=st.mean(guess(raw[f"idx__pgvector__{b}-efdef"],ex) for b in BUILDS); part=[]; stop={"full collection":[],"samples":[]}; order=[[int(i) for i in r] for r in np.load(S+"exact_top200.npz")["idx"]]
for v in ("rand300k","pages300k"):
    z=np.load(f"{V}x_pgvector__{v}.npz"); R=[[int(i) for i in r[:10]] for r in z["nq_truth"]]; part.append(guess(z["nq_D_I"],R)); sc=column(z["nq_D_S"])
    for q in range(len(R)):
        got={int(i) for i in z["nq_D_I"][q]}
        if R[q][0] not in got: stop["samples"].append((sc[q],next((r+1 for r,i in enumerate(R[q]) if i in got),11)))
for b in BUILDS:
    L,sc=raw[f"idx__pgvector__{b}-efdef"],raw[f"sims__pgvector__{b}-efdef"]
    for q in range(len(ex)):
        got={int(i) for i in L[q]}
        if ex[q][0] not in got: stop["full collection"].append((float(max(sc[q])),next((r+1 for r,i in enumerate(order[q]) if i in got),201)))
say("Section 4.3",f"answer loss of pgvector from the pattern of missing passages: full collection {full:.1f} (measured {st.mean(real):.1f}), samples {st.mean(part):.1f}, ratio {st.mean(part)/full:.2f}")
for k,v in stop.items(): say("Section 4.3",f"blind spots of pgvector, {k}: median best score {st.median(x[0] for x in v):.2f}, median rank of the best passage returned {st.median(x[1] for x in v):.0f}")
need=[np.load(f"{T}pockets_closest_b{b}_bge-small_nq.npz")["PC"] for b in range(3)]; miss_=[missed(np.load(f"{T}run_bge-small_M16_efc64_b{b}.npz")["nq_ef40_I"],t) for b in range(3)]; draws=json.load(open(T+"pocket_samples.json")); say("Section 4.3",f"list needed to reach the closest passage, median: blind spots {st.mean(st.median(int(x) for x,m_ in zip(n_,f) if m_) for n_,f in zip(need,miss_)):.0f}, other questions {st.mean(st.median(int(x) for x,m_ in zip(n_,f) if not m_) for n_,f in zip(need,miss_)):.0f}; samples of 300,000: {st.mean(v['list needed, blind spots: quartiles'][1] for k,v in draws.items() if k.startswith('300000')):.0f}")
# 10. NQ with the filter of the other question sets
keep=set(json.load(open(ROOT+"/data/qsets/nq__bge-small_answerable.json")))&set(asked); kept=[]; text=[]
for p in PRODUCTS:
    all_=blind_=0
    for b in BUILDS:
        L=raw[f"idx__{p}__{b}-efdef"]; A=[old(m_,f"{p}__{b}-efdef") for m_ in MODELS]
        for q in keep:
            x=st.mean(base[m_][names[q]]-a[names[q]] for m_,a in zip(MODELS,A)); f,k=pattern(L[q],ex[q]); all_+=x; blind_+=0 if f else x
            if f and k: kept.append(100*x)
    text.append(f"{100*blind_/all_:.0f}%")
say("Section 4.5",f"NQ with the filter of the other sets ({len(keep)} questions): net loss in blind spots {', '.join(text)}; closest returned, another of the first five missing {st.mean(kept):.1f} points (n={len(kept)})")
# 11. more repeats at less effort, PopQA; effort that the guard's cost buys; answers at equal cost; rates on every question set
tp=closest("bge-small","popqa"); text=[]
for p in PRODUCTS: z=np.load(f"{V}bge-small__{p}__v1.npz"); d=column(z["popqa_D_S"]); use=z["popqa_cal"]; cut=lowest([d[q] for q in range(3000) if use[q]],.20); a,b=missed(z["popqa_D_I"],tp),missed(z["popqa_U256_I"],tp); text.append(f"{p} {pct(b[q] if d[q]<cut else a[q] for q in range(3000)):.1f}%")
say("Section 4.5","PopQA, 20% repeated with effort 256: "+", ".join(text)); DEF=dict(qdrant=100,weaviate=100,chroma=100,milvus=16,pgvector=40); say("Section 4.5","effort added at the cost of the guard: "+", ".join(f"{p} +{json.load(open(f'{V}bge-small__{p}__v3.json'))['effort at the same cost']-DEF[p]}" for p in PRODUCTS))
for qset in ("nq","triviaqa","popqa"):
    res=[]
    for p in PRODUCTS:
        for tag in ("v6","v5"):
            f=[f"{V}answers_llama32-3b/bge-small__{qset}__{tag}__{k}.json" for k in ("exact",p+"_D",p+"_U512",p+"_EQ")]
            if all(os.path.exists(x) for x in f):
                e,a,u,s_=[{int(k):v["ok"] for k,v in json.load(open(x)).items()} for x in f]; z=np.load(f"{V}bge-small__{p}__{tag}.npz"); d=column(z[qset+"_D_S"]); use=z[qset+"_cal"]; cut=lowest([d[q] for q in range(len(d)) if use[q]],.10); res.append((st.mean(100*(e[q]-a[q]) for q in e),st.mean(100*(e[q]-(u[q] if d[q]<cut else a[q])) for q in e),st.mean(100*(e[q]-s_[q]) for q in e))); break
    if res: say("Section 4.5",f"{qset}, Llama 3.2 3B, mean of {len(res)} products: answer loss default {st.mean(x[0] for x in res):.1f}, guard {st.mean(x[1] for x in res):.1f}, uniform effort {st.mean(x[2] for x in res):.1f}")
rt=[json.load(open(V+f)) for f in sorted(os.listdir(V)) if f.startswith("rates_") and f.endswith(".json") and "pilot" not in f]
if rt: r_={f"{x['engine']} {k}":st.median(v["uniform"]["by round"][1:])/st.median(v["guard"]["by round"][1:]) for x in rt for k,v in x["sets"].items()}; say("Section 3.5",f"rate of the uniform effort / rate of the guard, {len(r_)} cases: "+", ".join(f"{k} {v:.2f}" for k,v in r_.items())+f"; largest difference {100*max(abs(v-1) for v in r_.values()):.0f}%")
# 12. rebuilds of every question set; list needed in one build for the failures of another; complete misses that the test exposes; growth of the second collection; repairs by kind of question
back={}
for emb,qset in SETS:
    t=closest(emb,qset); row=[]
    for p in PRODUCTS:
        F=[missed(np.load(f)[qset+"_D_I"],t) for f in [f"{V}{emb}__{p}__v{i}.npz" for i in range(1,10)]+[f"{V}rates_{emb}__{p}__lists.npz"] if os.path.exists(f) and qset+"_D_I" in np.load(f).files]
        if len(F)>1: back[emb,qset,p]=st.mean(100*sum(x and y for x,y in zip(a,b))/sum(a) for i,a in enumerate(F) for j,b in enumerate(F) if i!=j); row.append(f"{p} {back[emb,qset,p]:.0f}% ({len(F)} builds)")
    say("Section 4.2",f"{emb} {qset}, blind spots that return in another build: "+", ".join(row))
for name,C in (("other question sets, first model",[v for k,v in back.items() if k[0]!="minilm" and k[1]!="nq"]),("second model",[v for k,v in back.items() if k[0]=="minilm"])): say("Section 4.2",f"{name}: {min(C):.0f}% to {max(C):.0f}% return ({len(C)} cases)")
other=[(i,j) for i in range(3) for j in range(3) if i!=j]; N=range(len(need[0])); say("Section 4.3",f"list needed in one build, median: questions that fail in another build {st.mean(st.median(int(need[i][q]) for q in N if miss_[j][q]) for i,j in other):.0f}, the others {st.mean(st.median(int(need[i][q]) for q in N if not miss_[j][q]) for i,j in other):.0f}; more than 40 needed {st.mean(pct(need[i][q]>40 for q in N if miss_[j][q]) for i,j in other):.0f}% and {st.mean(pct(need[i][q]>40 for q in N if not miss_[j][q]) for i,j in other):.0f}%")
n_=h_=0
for emb,qset in SETS[:4]:
    t=closest(emb,qset)
    for p in PRODUCTS:
        z=np.load(f"{V}{emb}__{p}__v1.npz"); a,b=column(z[qset+"_D_S"]),column(z[qset+"_U512_S"])
        for q in range(len(t)):
            if not {int(i) for i in z[qset+"_D_I"][q]}&set(t[q]): n_+=1; h_+=b[q]>a[q]+1e-6
say("Section 4.4",f"complete misses that the second search exposes: {h_} of {n_} ({100*h_/n_:.0f}%)")
nocl=[(st.mean(100*json.load(open(f"{V}answers_{x}/bge-small__nq__v1__closed.json"))[str(q)]["ok"]-100*json.load(open(f"{V}answers_{x}/bge-small__nq__v1__pgvector_D.json"))[str(q)]["ok"] for x in MODELS)) for q in spots]; rnd=random.Random(5); bs=sorted(st.mean(rnd.choices(nocl,k=len(nocl))) for _ in range(4000)); say("Section 4.1",f"no passages against the returned ones: {st.mean(nocl):.1f} points [{bs[100]:.1f}, {bs[3899]:.1f}]")
t=closest("marco","marco"); lose=lambda L,R:(pct(R[q][0] not in {int(i) for i in L[q]} for q in range(len(R))),pct(not {int(i) for i in L[q]}&set(R[q]) for q in range(len(R)))); gm=json.load(open(T+"growth_marco.json")); fl=[lose(np.load(f"{T}run_marco_M16_efc64_b{b}.npz")["marco_ef40_I"],t) for b in range(3)]; say("Section 4.3",f"MS MARCO, white-box index, complete misses: samples of 300,000 {st.mean(v['complete miss %'] for k,v in gm.items() if k.startswith('300000|')):.1f}%, full collection {st.mean(x[1] for x in fl):.1f}%")
xs=[V+f"x_pgvector__marco300k_s{i}.npz" for i in (0,1) if os.path.exists(V+f"x_pgvector__marco300k_s{i}.npz")]
if xs: a=[lose(np.load(f)["marco_D_I"],[[int(i) for i in r[:10]] for r in np.load(f)["marco_truth"]]) for f in xs]; b=[lose(np.load(f)["marco_D_I"],t) for f in [f"{V}marco__pgvector__v{i}.npz" for i in (1,5)]+[V+"rates_marco__pgvector__lists.npz"] if os.path.exists(f)]; say("Section 4.3",f"MS MARCO, pgvector, complete misses: samples {st.mean(x[1] for x in a):.1f}%, full collection {st.mean(x[1] for x in b):.1f}% ({len(b)} builds)")
t=closest("bge-small","nq"); left={128:[],512:[]}
for b in range(3):
    z=np.load(f"{T}run_bge-small_M16_efc64_b{b}.npz"); f=missed(z["nq_ef40_I"],t)
    for e in left: g_=missed(z[f"nq_ef{e}_I"],t); left[e].append(100*sum(x and y for x,y in zip(f,g_))/sum(f))
say("Section 4.3","white-box index, blind spots with effort 40 that are still lost: "+", ".join(f"effort {e} {st.mean(v):.0f}%" for e,v in left.items()))
for emb,qset in SETS[:4]:
    t=closest(emb,qset); z=np.load(f"{V}{emb}__weaviate__v5.npz"); d=column(z[qset+"_D_S"]); use=z[qset+"_cal"]; cut=lowest([d[q] for q in range(len(d)) if use[q]],.10); a,b,c=[missed(z[f"{qset}_{k}_I"],t) for k in ("D","U512","MX")]; g=[b[q] if d[q]<cut else a[q] for q in range(len(d))]; x=sum(i and not j for i,j in zip(g,c)); y=sum(j and not i for i,j in zip(g,c)); f=f"{V}u203_rates_{emb}__weaviate.json"; r=json.load(open(f))["sets"][qset] if os.path.exists(f) else None
    say("Section 4.5",f"Weaviate, {qset}: guard {pct(g):.1f}%, uniform effort 203 {pct(c):.1f}% (only one of them wrong: {x} and {y}, p={min(1,2*sum(math.comb(x+y,i) for i in range(min(x,y)+1))/2**(x+y)):.2g})"+(f"; rate against the guard {st.median(r['uniform']['by round'][1:])/st.median(r['guard']['by round'][1:]):.2f}" if r else ""))
print("CHECK2_DONE")
