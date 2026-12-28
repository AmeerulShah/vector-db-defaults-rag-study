"""Closed-book control: the questions that are blind spots in pgvector's fourth build and have a reference answer (the same as in the list "nc"), asked without any passages. Decoding and scoring as in rag_answer_v.py; the request pauses while a database is timed (/tmp/timing_now).
Usage: closed_book.py <model_tag> <server_url> -> results/phaseV/answers_<model_tag>/bge-small__nq__v1__closed.json"""
import json, os, re, string, sys, time
import numpy as np, requests
m,url=sys.argv[1:3]; B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; fn=f"{V}/answers_{m}/bge-small__nq__v1__closed.json"
if os.path.exists(fn): print("exists",fn); sys.exit()
rows=json.load(open(f"{B}/data/qsets/nq.json")); X=np.load(f"{B}/results/phaseT/exact_bge-small.npz")["nq_I"][:,0]; D=np.load(f"{V}/bge-small__pgvector__v1.npz")["nq_D_I"]
keep=[j for j,r in enumerate(rows) if r["a"] and int(X[j]) not in set(D[j].tolist())]; SYS="Answer the question. Reply with only the short answer (a few words), no explanation."
def norm(s): s=s.lower(); s="".join(ch for ch in s if ch not in set(string.punctuation)); s=re.sub(r"\b(a|an|the)\b"," ",s); return " ".join(s.split())
out={}; t=time.time()
for j in keep:
    while os.path.exists("/tmp/timing_now"): time.sleep(3)
    a=requests.post(url+"/v1/chat/completions",json={"messages":[{"role":"system","content":SYS},{"role":"user","content":f"Question: {rows[j]['q']}?"}],"max_tokens":32,"temperature":0,"top_k":1,"cache_prompt":False,"seed":0},timeout=300).json()["choices"][0]["message"]["content"].strip(); na=norm(a); out[j]={"a":a,"ok":any(norm(g) in na for g in rows[j]["a"])}
json.dump(out,open(fn+".tmp","w")); os.replace(fn+".tmp",fn); print(m,"closed book",len(out),"questions, correct %.1f%%"%(100*np.mean([v["ok"] for v in out.values()])),round(time.time()-t),"s"); print("CLOSED_DONE",m)
