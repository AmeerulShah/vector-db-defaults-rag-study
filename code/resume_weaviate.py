"""Sends the objects again that a dropped connection lost during a load of Weaviate, so that the collection is complete. Usage: resume_weaviate.py <emb>"""
import os, sys, time
import numpy as np, weaviate
from weaviate.classes.query import Filter
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); emb=sys.argv[1]; X=np.load({"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(emb,f"{B}/data/nq__{emb}/corpus.npy"),mmap_mode="r"); N=len(X); c=weaviate.connect_to_local(port=8080,grpc_port=50051); col=c.collections.get("Bench"); t=time.time()
total=col.aggregate.over_all(total_count=True).total_count; print("objects",total,"of",N,flush=True); have=np.zeros(N,bool)
if total<N:
    for k,o in enumerate(col.iterator(include_vector=False,return_properties=["i"],cache_size=10000)):
        have[int(o.properties["i"])]=True
        if k%500000==0: print("listed",k,round(time.time()-t),"s",flush=True)
    miss=np.where(~have)[0]; print("missing",len(miss),miss[:3],miss[-3:],flush=True)
    with col.batch.fixed_size(batch_size=200) as b:
        for i in miss: b.add_object(properties={"i":int(i)},vector=X[i].tolist())
    print("failed again",len(col.batch.failed_objects),flush=True)
while True:
    n=col.aggregate.over_all(total_count=True).total_count
    if n>=N: break
    time.sleep(3)
print("RESUME_DONE objects",n,round(time.time()-t),"s",flush=True); c.close()
