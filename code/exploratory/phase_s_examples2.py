"""Examples table of the paper: question, right page, first page returned by pgvector default, answers of Qwen2.5 7B with exact and with default passages."""
import json, os
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
from datasets import load_dataset
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); c=load_dataset("BeIR/nq","corpus",split="corpus"); P=np.load(f"{B}/results/phaseS/per_query.npz"); I=P["idx__pgvector__dflt-efdef"]; s=P["sims__pgvector__dflt-efdef"]; X=np.load(f"{B}/results/phaseS/exact_top200.npz"); ei,es=X["idx"],X["sim"]; qs=json.load(open(f"{B}/data/qsets/nq.json"))
a=json.load(open(f"{B}/results/nq/answers_qwen25-7b/exact__default__k10.json")); d=json.load(open(f"{B}/results/nq/answers_qwen25-7b/pgvector__dflt-efdef__k10.json")); out=[]
want=("return of the mack","spirit in the sky","crock pot on low","cfc's discovered","make it or break it","book of eli","josey wales","all over","kudzu","bossa nova","seattle slew","saint of killers","home alone 2","suite judy","jeanie with","collection kettle","forbidden city to be built","two events said")
for q,r in enumerate(qs):
    if any(w in r["q"] for w in want):
        h=len(set(I[q].tolist())&set(ei[q][:10].tolist())); j=int(np.argmax(s[q])); k=r["id"]; out.append({"q":r["q"],"hits":h,"right":c[int(ei[q][0])]["title"],"right_score":round(float(es[q][0]),3),"got":c[int(I[q][j])]["title"],"got_score":round(float(s[q][j]),3),"others":[c[int(x)]["title"] for x in I[q][:5]],"gold":r["a"],"exact":a.get(k,{}).get("answer"),"default":d.get(k,{}).get("answer")})
json.dump(out,open(f"{B}/results/phaseS/examples2.json","w"),indent=1,ensure_ascii=False)
for o in out: print(json.dumps(o,ensure_ascii=False))
