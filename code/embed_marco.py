"""Second collection: a random 2,681,468 of the 8,841,823 MS MARCO passages (same size as the NQ collection, so only the content differs) and 3,000 random dev questions, embedded with bge-small like NQ.
Lean and resumable: streams the parquet file, writes a float32 memmap. Waits while a database is timed, while a language model uses the GPU, or when memory is short.
Usage: embed_marco.py get | run -> data/marco/{corpus.npy,passage_ids.npy,meta.json}, data/qsets/marco__marco.npy, data/qsets/marco.json"""
import hashlib, json, os, random, subprocess, sys, time
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY","1"); os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
import numpy as np
from huggingface_hub import hf_hub_download
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/data/marco"; os.makedirs(O,exist_ok=True); REV="a918e0d11a77ed33f42f29d98340b655593b96ad"; QREV="253fbf8a3f8d4a0932b63882b5162bedc84779f5"
get=lambda r,f,v:hf_hub_download(r,f,repo_type="dataset",revision=v)
cp=get("BeIR/msmarco","corpus/corpus-00000-of-00001.parquet",REV); qp=get("BeIR/msmarco","queries/queries-00000-of-00001.parquet",REV); rp=get("BeIR/msmarco-qrels","dev.tsv",QREV); print("files ready",flush=True)
if sys.argv[1]=="get": sys.exit()
import pyarrow.parquet as pq, torch
from sentence_transformers import SentenceTransformer
P=pq.ParquetFile(cp); T=P.metadata.num_rows; N=2681468; keep=np.zeros(T,bool); keep[np.random.default_rng(0).choice(T,N,replace=False)]=True; PRE="Represent this sentence for searching relevant passages: "; m=SentenceTransformer("BAAI/bge-small-en-v1.5",device="mps")
if not os.path.exists(f"{B}/data/qsets/marco__marco.npy"):
    ids=sorted({l.split("\t")[0] for l in open(rp).read().splitlines()[1:]},key=int); t=pq.read_table(qp); d=dict(zip(map(str,t["_id"].to_pylist()),t["text"].to_pylist())); pick=sorted(random.Random(0).sample(ids,3000),key=int); rows=[{"id":q,"q":d[q]} for q in pick]
    json.dump(rows,open(f"{B}/data/qsets/marco.json","w")); np.save(f"{B}/data/qsets/marco__marco.npy",m.encode([PRE+r["q"] for r in rows],batch_size=128,normalize_embeddings=True,convert_to_numpy=True).astype(np.float32)); print("questions",len(ids),"dev, kept",len(rows),rows[0],flush=True)
run=lambda c:subprocess.run(c,shell=True,capture_output=True,text=True).stdout.strip()
def ok():
    while run("pgrep -f '[l]at_repeat.py|[l]lama-server'") or int(run("memory_pressure -Q | tail -1").split(":")[1].strip(" %"))<12: time.sleep(20)
fn=f"{O}/corpus.npy"; pf=f"{O}/progress.json"; s0=json.load(open(pf))["done"] if os.path.exists(pf) else 0; C=np.lib.format.open_memmap(fn,mode="r+") if s0 else np.lib.format.open_memmap(fn,mode="w+",dtype=np.float32,shape=(N,384))
np.save(f"{O}/passage_ids.npy",np.where(keep)[0].astype(np.int32)); pos=0; row=0; buf=[]; t0=time.time()
def flush(b,at):
    for i in range(0,len(b),2500):          # small pieces, and give the GPU memory back after each, so that the process stays near 1 GB
        ok(); C[at+i:at+i+len(b[i:i+2500])]=m.encode(b[i:i+2500],batch_size=64,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True); torch.mps.empty_cache()
for b in P.iter_batches(batch_size=20000,columns=["title","text"]):
    k=keep[row:row+b.num_rows]; row+=b.num_rows; c=int(k.sum())
    if pos+c<=s0: pos+=c; continue
    ti,tx=b.column(0).to_pylist(),b.column(1).to_pylist(); tt=[((ti[i] or "")+"\n"+(tx[i] or "")).strip() for i in np.where(k)[0]]; flush(tt,pos); pos+=c
    if (row//20000)%10==0 or row>=T: C.flush(); json.dump({"done":pos},open(pf,"w")); print("embedded",pos,"of",N,round(time.time()-t0),"s",flush=True)
C.flush(); json.dump({"done":pos},open(pf,"w")); h=hashlib.sha256()
for s in range(0,N,200000): h.update(np.ascontiguousarray(C[s:s+200000]).tobytes())
json.dump({"dataset":"BeIR/msmarco","revision":REV,"n_total":T,"n":N,"seed":0,"model":"BAAI/bge-small-en-v1.5","dim":384,"sha256":h.hexdigest()},open(f"{O}/meta.json","w"),indent=1); print("MARCO_DONE",C.shape,pos,flush=True)
