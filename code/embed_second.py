"""Second embedding model on the same NQ corpus, plus two extra question sets (TriviaQA, PopQA) for both embedding models.
Lean: reads the cached Arrow corpus in slices, writes float32 memmap, resumable. Usage: embed_second.py qsets | corpus <hf_model> <tag>"""
import json, os, sys, time, random, hashlib
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY","1"); os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); QS=f"{B}/data/qsets"
MODELS={"bge-small":("BAAI/bge-small-en-v1.5","Represent this sentence for searching relevant passages: "),"minilm":("sentence-transformers/all-MiniLM-L6-v2","")}
if sys.argv[1]=="qsets":
    rnd=random.Random(0); S={}
    t=load_dataset("mandarjoshi/trivia_qa","unfiltered.nocontext",split="validation"); ix=sorted(rnd.sample(range(len(t)),3000))
    S["triviaqa"]=[{"id":f"tqa{i}","q":t[i]["question"].strip(),"a":sorted(set([t[i]["answer"]["value"]]+list(t[i]["answer"]["aliases"])))} for i in ix]
    p=load_dataset("akariasai/PopQA",split="test"); ix=sorted(rnd.sample(range(len(p)),3000))
    S["popqa"]=[{"id":f"pop{i}","q":p[i]["question"].strip(),"a":json.loads(p[i]["possible_answers"])} for i in ix]
    nq=load_dataset("BeIR/nq","queries",split="queries"); ids=json.load(open(f"{B}/data/nq/query_ids.json")); T={str(x["_id"]):x["text"] for x in nq}; A=json.load(open(f"{B}/data/nq/answers.json"))
    S["nq"]=[{"id":q,"q":T[q],"a":A.get(q)} for q in ids]
    for n,rows in S.items(): json.dump(rows,open(f"{QS}/{n}.json","w")); print(n,len(rows),rows[0],flush=True)
    for tag,(mid,pre) in MODELS.items():
        m=SentenceTransformer(mid,device="mps")
        for n,rows in S.items():
            V=m.encode([pre+r["q"] for r in rows],batch_size=128,normalize_embeddings=True,convert_to_numpy=True).astype(np.float32); np.save(f"{QS}/{n}__{tag}.npy",V); print(tag,n,V.shape,flush=True)
    d=np.abs(np.load(f"{QS}/nq__bge-small.npy")-np.load(f"{B}/data/nq/queries.npy")).max(); print("check vs stored bge queries, max abs diff",d); print("QSETS_DONE",flush=True)
else:
    mid,tag=sys.argv[2],sys.argv[3]; out=f"{B}/data/nq__{tag}"; os.makedirs(out,exist_ok=True); m=SentenceTransformer(mid,device="mps"); c=load_dataset("BeIR/nq","corpus",split="corpus"); N=len(c); dim=m.get_sentence_embedding_dimension()
    fn=f"{out}/corpus.npy"; pf=f"{out}/progress.json"; s0=json.load(open(pf))["done"] if os.path.exists(pf) else 0
    C=np.lib.format.open_memmap(fn,mode="r+") if s0 else np.lib.format.open_memmap(fn,mode="w+",dtype=np.float32,shape=(N,dim)); t=time.time(); W=20000
    for s in range(s0,N,W):
        b=c[s:s+W]; C[s:s+W]=m.encode([(a+"\n"+x).strip() for a,x in zip(b["title"],b["text"])],batch_size=256,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
        if (s//W)%5==4 or s+W>=N: C.flush(); json.dump({"done":min(s+W,N)},open(pf,"w")); print("embedded",min(s+W,N),"of",N,round(time.time()-t),"s",flush=True)
    json.dump({"model":mid,"n":N,"dim":dim,"sec":round(time.time()-t),"sha256":hashlib.sha256(C.tobytes()).hexdigest() if N*dim*4<5e9 else None},open(f"{out}/meta.json","w")); print("CORPUS_DONE",C.shape,flush=True)
