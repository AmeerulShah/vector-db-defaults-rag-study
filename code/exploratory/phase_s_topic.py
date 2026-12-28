"""Which questions fail? Rule-based label: is the right page about a titled work (film, song, show, book, game, album, play)? The label comes only from the first passage of the page of the exact best match, never from search results.
Compares complete-miss and failure rates for the two groups in every product and in the white-box index."""
import json, os, re
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
from datasets import load_dataset
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); c=load_dataset("BeIR/nq","corpus",split="corpus"); T=c.data.column("title").to_pylist() if hasattr(c.data,"column") else c["title"]; first={}
for i,t in enumerate(T): first.setdefault(t,i)
K=r"(film|movie|song|single|album|EP|soundtrack|television series|TV series|television show|TV show|sitcom|soap opera|miniseries|web series|series|show|novel|novella|book|short story|poem|video game|game|play|musical|opera|franchise|comic|manga|anime|episode|ballad|hymn|nursery rhyme|painting)"
PAR=re.compile(r"\((?:[^)]*\b)?"+K+r"\)",re.I); DEF=re.compile(r"\b(is|was|are|were)\b[^.]{0,30}\b(a|an|the)\b[^.]{0,140}?\b"+K+r"s?\b",re.I)
X=np.load(f"{B}/results/phaseT/exact_bge-small.npz"); P=np.load(f"{B}/results/phaseS/per_query.npz"); W=np.load(f"{B}/results/phaseT/run_bge-small_M16_efc64_b0.npz"); hit=lambda I,E:np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(I,E)]); out={}
for qn in ("nq","triviaqa","popqa"):
    E=X[f"{qn}_I"][:,:10]; rows=json.load(open(f"{B}/data/qsets/{qn}.json")); pg=[T[int(r[0])] for r in E]; fp=[c[int(first[p])]["text"][:400] for p in pg]; w=np.array([bool(PAR.search(p)) or bool(DEF.search(re.split(r"(?<=[a-z\)])\. ",t)[0][:300])) for p,t in zip(pg,fp)])
    o={"questions about a titled work %":round(100*float(w.mean()),1),"n":[int(w.sum()),int((~w).sum())]}
    runs={"white-box":hit(W[f"{qn}_ef40_I"],E)}
    if qn=="nq":
        for e in ("qdrant","weaviate","chroma","pgvector","milvus"): runs[e]=hit(P[f"idx__{e}__dflt-efdef"],E)
    for k,h in runs.items():
        a=[100*float((h[w]==0).mean()),100*float((h[~w]==0).mean()),100*float((h[w]<=5).mean()),100*float((h[~w]<=5).mean())]; o[k]={"complete miss % titled vs other":[round(a[0],2),round(a[1],2),round(a[0]/max(a[1],1e-9),1)],"failure % titled vs other":[round(a[2],2),round(a[3],2),round(a[2]/max(a[3],1e-9),1)],"share of complete misses that are about titled works %":round(100*float(w[h==0].mean()),1) if (h==0).any() else None}
    out[qn]=o; rng=np.random.default_rng(3)
    if qn=="nq":
        print("CHECK labels, 25 random titled:",[(rows[i]["q"],pg[i]) for i in rng.choice(np.where(w)[0],25,replace=False)]); print("CHECK labels, 25 random other:",[(rows[i]["q"],pg[i]) for i in rng.choice(np.where(~w)[0],25,replace=False)]); print("complete misses labelled other (white-box):",[(rows[i]["q"],pg[i]) for i in np.where((runs["pgvector"]==0)&~w)[0]][:60])
json.dump(out,open(f"{B}/results/phaseS/topic.json","w"),indent=1); print(json.dumps(out,indent=1))
