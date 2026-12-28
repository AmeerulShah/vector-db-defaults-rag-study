"""The mixed setting (run_guard.py, MX) for a collection whose run started before that setting existed: waits until the collection is loaded, then searches it once with the effort of MX while the run goes on (only times would suffer, results do not). Usage: mx_extra.py <emb> chroma <build_tag> <log file> -> results/phaseV/<emb>__chroma__<tag>mx.npz"""
import os, sys, time
import numpy as np, chromadb
emb,eng,tag,log=sys.argv[1:5]; assert eng=="chroma"; B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; t0=time.time()
while f"{emb}__{eng}__{tag}: load" not in open(log).read():
    time.sleep(2)
    if time.time()-t0>7200: sys.exit("no load")
c=chromadb.HttpClient(host="127.0.0.1",port=8000).get_collection("bench"); print("rows",c.count(),flush=True); o={}
for q in (("marco",) if emb=="marco" else ("nq","triviaqa","popqa")):
    Q=np.load(f"{B}/data/qsets/{q}__{emb}.npy"); I=np.full((len(Q),10),-1,np.int32); S=np.full((len(Q),10),-9,np.float32)
    for j,x in enumerate(Q): r=c.query(query_embeddings=[x.tolist()],n_results=128,include=["distances"]); I[j]=[int(i) for i in r["ids"][0][:10]]; S[j]=[1-float(d)/2 for d in r["distances"][0][:10]]
    o[f"{q}_MX_I"],o[f"{q}_MX_S"]=I,S; print(q,"MX done",round(time.time()-t0),"s",flush=True)
np.savez_compressed(f"{V}/{emb}__{eng}__{tag}mx.npz",**o); print("MX_EXTRA_DONE",flush=True)
