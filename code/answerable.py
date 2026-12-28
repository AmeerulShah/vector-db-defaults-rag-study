"""Pre-declared filter (2026-12-26, before any TriviaQA/PopQA answers were generated): keep a question only if one of its exact top-20 passages contains a gold answer
(normalised string match, answers of length >= 2 characters after normalisation). Writes data/qsets/<set>__<emb>_answerable.json (row numbers)."""
import json, os, re, string, sys
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
from datasets import load_dataset
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); tag=sys.argv[1]; X=np.load(f"{B}/results/phaseT/exact_{tag}.npz"); c=load_dataset("BeIR/nq","corpus",split="corpus")
def norm(s):
    s=s.lower(); s="".join(ch if ch not in set(string.punctuation) else " " for ch in s); s=re.sub(r"\b(a|an|the)\b"," ",s); return " "+" ".join(s.split())+" "
for qn in ("nq","triviaqa","popqa"):
    rows=json.load(open(f"{B}/data/qsets/{qn}.json")); I=X[f"{qn}_I"][:,:20]; u=np.unique(I); txt={}
    for s in range(0,len(u),5000):
        b=c[[int(i) for i in u[s:s+5000]]]; txt.update({int(i):norm(t+" "+x) for i,t,x in zip(u[s:s+5000],b["title"],b["text"])})
    keep=[]; top5=0
    for j,r in enumerate(rows):
        if not r["a"]: continue
        A=[norm(a) for a in r["a"] if len(norm(a).strip())>=2]; hit=[any(a in txt[int(i)] for a in A) for i in I[j]]
        if any(hit): keep.append(j); top5+=any(hit[:5])
    json.dump(keep,open(f"{B}/data/qsets/{qn}__{tag}_answerable.json","w")); print(tag,qn,"questions",len(rows),"answerable (exact top-20 holds an answer)",len(keep),"of which in top-5",top5,flush=True)
