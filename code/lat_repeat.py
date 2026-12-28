"""Clean timing on a database that is already loaded: three rounds, order of the search modes rotated, nothing else running. NQ questions, one query at a time through the public client.
Usage: lat_repeat.py <emb> <engine> <build_tag> -> results/phaseV/lat_<emb>__<engine>__<tag>.json (mean, median, p95, p99 per mode and round; guard = default + second search when the best score is below the stored threshold)
More effort for every search uses the setting made for it (vclient.py); in Weaviate and Chroma that is a collection setting. Ends with the load test."""
import json, os, subprocess, sys, time
import numpy as np
from vclient import Client
emb,eng,btag=sys.argv[1:4]; B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseV"; 
if eng=="weaviate" and not os.path.exists(f"{O}/{emb}__{eng}__{btag}.npz"):      # the load lost a batch: complete the collection, then make the guard run on it
    time.sleep(20); subprocess.run([sys.executable,"resume_weaviate.py",emb]); subprocess.run([sys.executable,"run_guard.py",emb,eng,btag],env=dict(os.environ,NOLOAD="1"))
LQ=int(os.environ.get("LIMQ","0")) or None; Q=np.load(f"{B}/data/qsets/nq__{emb}.npy")[:LQ]; meta=json.load(open(f"{O}/{emb}__{eng}__{btag}.json")); thr=meta["thr"]["nq"]; HI=512; c=Client(eng); ov=lambda a,b:float(np.mean([len(set(x)&set(y)) for x,y in zip(a,b)]))
if subprocess.run("pgrep -f '[e]mbed_marco.py run'",shell=True,capture_output=True).stdout: time.sleep(45)      # the embedding job pauses itself while this script runs
if eng=="chroma":      # does the collection setting take effect on a loaded index? if not, effort is raised by asking for more results
    a=[c.one(q)[0] for q in Q[:400]]; b=[c.one(q,HI)[0] for q in Q[:400]]; c.mod=True
    try: c.uniform(HI); time.sleep(3); m=[c.one(q)[0] for q in Q[:400]]; c.uniform(None); time.sleep(1); c.mod=ov(m,b)>ov(a,b)+.7*(10-ov(a,b)); print("chroma: overlap with effort 512: default",ov(a,b),"collection setting",ov(m,b),"->",c.mod,flush=True)
    except Exception as x: c.mod=False; print("chroma: collection setting failed",str(x)[:200],flush=True)
if eng=="milvus":
    try: from pymilvus import connections, utility; connections.connect(uri="http://127.0.0.1:19530"); s=utility.get_query_segment_info("bench"); print("milvus segments",len(s),[x.num_rows for x in s],flush=True); json.dump([x.num_rows for x in s],open(f"{O}/milvus_segments_{emb}_{btag}.json","w"))
    except Exception as x: print("milvus segment info failed",str(x)[:200],flush=True)
if eng=="qdrant":
    i=c.c.get_collection("bench"); print("qdrant segments",i.segments_count,"points",i.points_count,flush=True); json.dump({"segments":i.segments_count,"points":i.points_count},open(f"{O}/qdrant_segments_{emb}_{btag}.json","w"))
M=["D","U128","U256","U512","G"]; out={"load_avg_start":os.getloadavg(),"rounds":[],"chroma_setting":bool(getattr(c,"mod",None))}; ids={}
for q in Q[:300]: c.one(q); c.one(q,HI)
for rd in range(3):
    R={}
    for m in M[rd:]+M[:rd]:
        ef=None if m in "DG" else int(m[1:]); L=np.zeros(len(Q)); F=0; I=np.full((len(Q),10),-1,np.int32)
        if ef: c.uniform(ef); time.sleep(1); [c.one(q) for q in Q[:50]]
        for j,q in enumerate(Q):
            t=time.perf_counter(); r,s=c.one(q)
            if m=="G" and s<thr: r,_=c.one(q,HI); F+=1
            L[j]=1000*(time.perf_counter()-t); I[j,:len(r)]=r
        if ef: c.uniform(None)
        if rd==0: ids[f"nq_{m}_I"]=I
        R[m]={"mean":float(L.mean()),"p50":float(np.median(L)),"p95":float(np.percentile(L,95)),"p99":float(np.percentile(L,99)),"flagged%":100*F/len(Q)}
    out["rounds"].append(R); print(eng,"round",rd,{m:[round(v,2) for v in list(R[m].values())] for m in M},flush=True)
np.savez_compressed(f"{O}/latids_{emb}__{eng}__{btag}.npz",**ids)
out["load_avg_end"]=os.getloadavg(); out["median_of_rounds"]={m:{k:float(np.median([r[m][k] for r in out["rounds"]])) for k in ("mean","p50","p95","p99")} for m in M}; json.dump(out,open(f"{O}/lat_{emb}__{eng}__{btag}.json","w"),indent=1); print("LAT_DONE",eng,out["median_of_rounds"],flush=True)
if eng=="pgvector":      # one exact search inside the database, for comparison: no index, all passages read
    c.c.execute("SET enable_indexscan = off"); L=[]
    for q in Q[:20]: t=time.perf_counter(); c.c.execute("SELECT id FROM bench ORDER BY embedding <=> %s LIMIT 10",(q,)).fetchall(); L.append(1000*(time.perf_counter()-t))
    c.c.execute("RESET enable_indexscan"); out["exact_ms"]={"median":float(np.median(L)),"n":len(L)}; json.dump(out,open(f"{O}/lat_{emb}__{eng}__{btag}.json","w"),indent=1); print("exact search in pgvector, ms",round(float(np.median(L))),flush=True)
c.close(); subprocess.run([sys.executable,"load_test.py",emb,eng,btag],env=dict(os.environ,CHROMA_MOD=json.dumps(bool(getattr(c,"mod",None)))))
if emb=="bge-small": subprocess.run([sys.executable,"guard_live.py",eng])
os._exit(0)
