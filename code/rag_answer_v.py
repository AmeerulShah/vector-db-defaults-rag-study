"""Answers for the phase V runs (live guard, one build per product). Same prompt, decoding and scoring as rag_answer.py.
nq + bge-small: all questions with a gold answer, lists D, U128, U256, U512 (first study's prompts are reused from its cache, read only).
Other sets: only questions whose exact top-20 passages hold a gold answer (filter declared before any answer was generated), lists D and U512. The guard is a mix of D and U512 (its second search IS the U512 search), so it needs no extra generation.
Usage: rag_answer_v.py <emb> <qset> <build_tag> <model_tag> <server_url|count> [engine ...]"""
import glob, hashlib, json, os, re, string, sys, time
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np, requests
from datasets import load_dataset
emb,qset,btag,mtag,url=sys.argv[1:6]; ENG=sys.argv[6:] or ["qdrant","weaviate","chroma","pgvector","milvus"]; C=5; B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); R=f"{B}/results/phaseV/answers_{mtag}"; os.makedirs(R,exist_ok=True)
main=(emb=="bge-small" and qset=="nq"); like=main or qset=="nqeven"; rows=json.load(open(f"{B}/data/qsets/{'nq' if like else qset}.json"))
keep=[j for j,r in enumerate(rows) if r["a"]] if like else json.load(open(f"{B}/data/qsets/{qset}__{emb}_answerable.json"))
runs={} if qset=="nqeven" else {"exact":np.load(f"{B}/results/phaseT/exact_{emb}.npz")[f"{qset}_I"][:,:10]}
for e in ([] if qset=="nqeven" else ENG):
    f=f"{B}/results/phaseV/{emb}__{e}__{btag}.npz"
    if not os.path.exists(f): continue
    z=np.load(f)
    for m in (("D","EQ","MX","U128","U256","U512") if main else ("D","EQ","MX","U512") if btag in ("v5","v6") else ("D","U512")):
        if f"{qset}_{m}_I" in z.files: runs[f"{e}_{m}"]=z[f"{qset}_{m}_I"]      # EQ: more effort for all at the cost of the guard (equal_cost.py); MX: half of that, the other half repeats the lowest 5% (run_guard.py)
    if main and btag=="v1":      # CF: the same right passages are lost, but the next best ones of the exact ranking (11th, 12th, ...) take their place instead of what the search returned
        T_=np.load(f"{B}/results/phaseT/exact_{emb}.npz")["nq_I"]; D_=z["nq_D_I"]; runs[f"{e}_CF"]=np.array([([int(x) for x in t[:10] if x in set(d.tolist())]+[int(x) for x in t[10:20]])[:10] for t,d in zip(T_,D_)],np.int64)
if (main and btag=="v1") or qset=="nqeven":      # controls. evenNN: the same loss spread evenly over all questions (every question loses the same number of its ten right passages, chosen at random; the next best passages move up)
    T=np.load(f"{B}/results/phaseT/exact_{emb}.npz")["nq_I"]
    for r_,m_ in (((90,1),) if main else ((70,3),(50,5))):
        g_=np.random.default_rng(2026+r_); drop=[set(g_.choice(10,m_,replace=False).tolist()) for _ in T]; runs[f"even{r_}"]=np.array([[int(t[i]) for i in range(10) if i not in dr]+[int(x) for x in t[10:10+m_]] for t,dr in zip(T,drop)],np.int64)
    if main: runs["next10"]=T[:,10:20]      # a question that loses all ten right passages and gets the ten next best ones (answered for a fixed random 1,000 questions; used for the control in which a random 10% of the questions lose everything)
    if main:                    # two real indexes with the same average recall and very different numbers of complete misses (white-box graph index at effort 40, cluster index at 24 probes)
        runs["nc"]=T[:,1:11]      # only the closest passage is taken away, the other nine stay (answered for the questions whose closest passage pgvector lost, fourth build)
        runs["wbgraph"]=np.load(f"{B}/results/phaseT/run_bge-small_M16_efc64_b0.npz")["nq_ef40_I"]; runs["wbcluster"]=np.load(f"{B}/results/phaseT/ivf_bge-small_L1638_b0.npz")["nq_p24_I"]
if main and os.path.exists(f"{B}/results/phaseV/kw_pgvector.npz") and "pgvector_D" in runs:      # keyword search instead of a second vector search for the searches the guard repeats
    k_=np.load(f"{B}/results/phaseV/kw_pgvector.npz"); runs["pgvector_KW"]=np.where(k_["flagged"][:,None],k_["I"],runs["pgvector_D"])
if main and not os.environ.get("CONTROLS"): runs={k:v for k,v in runs.items() if k not in ("even90","next10","pgvector_KW")}      # synthetic controls and the keyword list: answered by two models, not used in the final text
if main and mtag=="qwen25-7b": runs={k:v for k,v in runs.items() if k not in ("even90","next10")}      # synthetic controls: the three smaller models
if not like and len(keep)>1000: keep=sorted(int(x) for x in np.random.default_rng(1000).choice(keep,1000,replace=False))      # other workloads: a fixed random 1,000 of the answerable questions
sub={"next10":sorted(int(x) for x in np.random.default_rng(1010).choice(keep,1000,replace=False))} if main else {}
if "nc" in runs: pv=np.load(f"{B}/results/phaseV/bge-small__pgvector__v1.npz")["nq_D_I"]; sub["nc"]=[j for j in keep if int(runs["exact"][j][0]) not in set(pv[j].tolist())]
runs={k:v for k,v in runs.items() if not os.path.exists(f"{R}/{emb}__{qset}__{btag}__{k}.json")}
if not runs: print("nothing to do",mtag,emb,qset); sys.exit()
corpus=load_dataset("BeIR/nq","corpus",split="corpus"); need=np.unique(np.concatenate([I[keep][:,:C].ravel() for I in runs.values()])); need=need[need>=0]; txt={}
for s in range(0,len(need),5000):
    b=corpus[[int(i) for i in need[s:s+5000]]]; txt.update({int(i):(t+"\n"+x).strip() for i,t,x in zip(need[s:s+5000],b["title"],b["text"])})
SYS="Answer the question using the passages. Reply with only the short answer (a few words), no explanation."
def prompt(q,docs):
    ctx="\n\n".join(f"[{i+1}] {txt[int(d)]}" for i,d in enumerate(docs) if d>=0); q=q if like else q.rstrip("? "); return [{"role":"system","content":SYS},{"role":"user","content":f"Passages:\n{ctx}\n\nQuestion: {q}?"}]
sha=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
cf=f"{R}/gen_cache_{emb}_{qset}.json"; cache=json.load(open(cf)) if os.path.exists(cf) else {}; old={}
if like: old=json.load(open(f"{B}/results/nq/answers_{mtag}/gen_cache.json"))
if url=="count":
    P={}; 
    for name,I in runs.items():
        k=[sha(prompt(rows[j]["q"],I[j][:C])) for j in sub.get(name,keep)]; new=[h for h in k if h not in cache and h not in old and h not in P]; P.update(dict.fromkeys(new)); print(name,"prompts",len(k),"new",len(new))
    print("COUNT",mtag,emb,qset,"new prompts",len(P)); sys.exit()
def norm(s):
    s=s.lower(); s="".join(ch for ch in s if ch not in set(string.punctuation)); s=re.sub(r"\b(a|an|the)\b"," ",s); return " ".join(s.split())
new=0; t=time.time()
def gen(p):
    global new
    h=sha(p)
    if h in old: return old[h]
    if h not in cache:
        cache[h]=requests.post(url+"/v1/chat/completions",json={"messages":p,"max_tokens":32,"temperature":0,"top_k":1,"cache_prompt":False,"seed":0},timeout=300).json()["choices"][0]["message"]["content"].strip(); new+=1
        if new%100==0: json.dump(cache,open(cf+".tmp","w")); os.replace(cf+".tmp",cf); print("  ",name,new,"new",round((time.time()-t)/new,2),"s each",flush=True)
    return cache[h]
for name,I in runs.items():
    out={}
    for j in sub.get(name,keep):
        a=gen(prompt(rows[j]["q"],I[j][:C])); na=norm(a); out[j]={"a":a,"ok":any(norm(g) in na for g in rows[j]["a"]) if like else any(norm(g) and norm(g) in na for g in rows[j]["a"])}
    json.dump(cache,open(cf+".tmp","w")); os.replace(cf+".tmp",cf); json.dump(out,open(f"{R}/{emb}__{qset}__{btag}__{name}.json","w")); print(mtag,emb,qset,name,"accuracy %.2f%%"%(100*np.mean([v["ok"] for v in out.values()])),"new",new,round(time.time()-t),"s",flush=True)
print("ANSWERS_DONE",mtag,emb,qset,flush=True)
