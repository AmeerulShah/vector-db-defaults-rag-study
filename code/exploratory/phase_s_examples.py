"""Phase S5: what do blind-spot questions look like? Prints questions that fail in many builds/engines with the right and the returned best passage and the two answers."""
import json, os
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
from datasets import load_dataset
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseS"; P=np.load(f"{O}/per_query.npz"); X=np.load(f"{O}/exact_top200.npz"); ei,es=X["idx"],X["sim"]; n=len(ei)
c=load_dataset("BeIR/nq","corpus",split="corpus"); qs=json.load(open(f"{B}/data/qsets/nq.json"))
rec=lambda nm:np.array([len(set(P[f"idx__{nm}"][q])&set(ei[q][:10]))/10 for q in range(n)])
runs=[f"{e}__{b}-efdef" for e in ("qdrant","weaviate","chroma","pgvector","milvus") for b in ("dflt","dfltrep1","dfltrep2")]; F=np.stack([rec(r)<=.5 for r in runs]); k=F.sum(0)
pg=np.stack([rec(f"pgvector__{b}-efdef") for b in ("dflt","dfltrep1","dfltrep2")])
def same_page(ix): t=[c[int(i)]["title"] for i in ix]; return max(t.count(x) for x in t)/len(t)
sel=np.where((pg.max(0)==0))[0]; print("queries with ZERO recall in all three pgvector builds:",len(sel)); ax=json.load(open(f"{B}/results/nq/answers_qwen25-7b/exact__default__k10.json")); ad=json.load(open(f"{B}/results/nq/answers_qwen25-7b/pgvector__dflt-efdef__k10.json"))
rows=[]
for q in sel[np.argsort(-k[sel])][:25]:
    r=P["idx__pgvector__dflt-efdef"][q]; s=P["sims__pgvector__dflt-efdef"][q]; j=int(np.argmax(s)); a=c[int(ei[q][0])]; b=c[int(r[j])]; qid=qs[q]["id"]
    row={"q":qs[q]["q"],"gold":qs[q]["a"],"fails_in_of_15":int(k[q]),"right":a["title"],"right_sim":round(float(es[q][0]),3),"right_text":a["text"][:110],"got":b["title"],"got_sim":round(float(s[j]),3),"got_text":b["text"][:110],"ans_exact":ax.get(qid,{}).get("answer"),"ans_default":ad.get(qid,{}).get("answer"),"same_page_true10":same_page(ei[q][:10])}; rows.append(row); print(json.dumps(row,ensure_ascii=False))
rng=np.random.default_rng(0); good=np.where(k==0)[0]; bad=np.where(pg.max(0)<=.5)[0]; allp=np.where(pg.max(0)==0)[0]
print("share of the true top-10 that come from one page: never fail %.2f | fail<=.5 in all pgvector builds %.2f | zero in all %.2f"%tuple(np.mean([same_page(ei[q][:10]) for q in S]) for S in (rng.choice(good,400,replace=False),bad,allp)))
json.dump(rows,open(f"{O}/examples.json","w"),indent=1,ensure_ascii=False)
