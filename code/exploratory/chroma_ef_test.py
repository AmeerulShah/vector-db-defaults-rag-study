"""Does Chroma's collection setting for the search effort take effect (a) on a loaded index, (b) after a restart of the server, (c) when set at creation? 20,000 passages, 400 questions; answer = overlap of the ten results with those of a search that asks for 512 results. Usage: chroma_ef_test.py before|after"""
import json, os, sys, time
import numpy as np, chromadb
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); X=np.asarray(np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r")[:40000]); Q=np.load(f"{B}/data/qsets/nq__bge-small.npy")[:400]
c=chromadb.HttpClient(host="127.0.0.1",port=8010); ov=lambda a,b:round(float(np.mean([len(set(x)&set(y)) for x,y in zip(a,b)])),3)
s=lambda col,k=10:[col.query(query_embeddings=[q.tolist()],n_results=k,include=["distances"])["ids"][0][:10] for q in Q]
def timed(col,k=10):
    t=time.perf_counter(); r=s(col,k); return r,round(1000*(time.perf_counter()-t)/len(Q),2)
if sys.argv[1]=="before":
    for nm,cfg in (("plain",None),("low",{"hnsw":{"ef_search":10}}),("high",{"hnsw":{"ef_search":512}})):
        col=c.create_collection(nm,embedding_function=None,**({"configuration":cfg} if cfg else {}))
        for i in range(0,len(X),4000): col.add(ids=[str(j) for j in range(i,min(i+4000,len(X)))],embeddings=X[i:i+4000].tolist())
col={k:c.get_collection(k,embedding_function=None) for k in ("plain","low","high")}
ref,t0=timed(col["plain"],512); 
for k in col: r,t=timed(col[k]); print(sys.argv[1],"collection",k,"overlap with the 512-result search",ov(r,ref),"ms",t,"config",json.dumps(col[k].configuration.get("hnsw")) if hasattr(col[k],"configuration") else "",flush=True)
print("asking for 512 results, ms",t0)
if sys.argv[1]=="before":
    col["plain"].modify(configuration={"hnsw":{"ef_search":10}}); time.sleep(3); r,t=timed(col["plain"]); print("after modify to 10, no restart: overlap",ov(r,ref),"ms",t,flush=True)
