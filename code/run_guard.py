"""Phase V: one default build of one engine on the 2.68M-passage collection, then for three question sets:
default search (D), uniform higher effort (U128, U256, H512) and the guard (G: default search, then one high-effort search only when the best returned score is low).
Everything goes through the engine's public client, one query at a time; ids, best scores and per-query latency are stored.
EQ: the uniform effort that costs as much as a guard that repeats 10% (measured on Natural Questions by equal_cost.py). MX: see below. Environment MODES="EQ,U512" runs only these (and MX) after the default search (the guard is then the mix of D and U512).
Loading code and defaults are those of engines.py (unchanged). Usage: run_guard.py <bge-small|minilm|marco> <engine> <build_tag> [limit_docs]"""
import json, os, sys, time
import numpy as np
from engines import ENGINES
emb,eng,btag=sys.argv[1],sys.argv[2],sys.argv[3]; LIM=int(sys.argv[4]) if len(sys.argv)>4 else 0
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseV"; os.makedirs(O,exist_ok=True); fn=f"{O}/{emb}__{eng}__{btag}{'__n'+str(LIM) if LIM else ''}"
if os.path.exists(fn+".npz"): print("exists",fn); sys.exit()
X=np.load({"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}.get(emb,f"{B}/data/nq__{emb}/corpus.npy"),mmap_mode="r"); X=X[:LIM] if LIM else X; ids=list(range(len(X)))
QS={n:np.load(f"{B}/data/qsets/{n}__{emb}.npy") for n in (("marco",) if emb=="marco" else ("nq","triviaqa","popqa"))}
if LIM: QS={n:v[:400] for n,v in QS.items()}
e=ENGINES[eng](); t=time.time()
if os.environ.get("NOLOAD"):      # the collection is already in the database (used once, after a dropped connection during a load; see resume_weaviate.py)
    import weaviate; from weaviate.classes.config import Reconfigure; e.c=weaviate.connect_to_local(port=8080,grpc_port=50051); e.col=e.c.collections.get("Bench"); e.ids=ids; e.R=Reconfigure
else: e.load(ids,X,build=None)
load=time.time()-t; print(f"{fn}: load {load:.0f}s",flush=True)
HI=512; EQ=dict(qdrant=163,weaviate=306,chroma=157,milvus=80,pgvector=115); MX=dict(qdrant=132,weaviate=203,chroma=128,milvus=48,pgvector=78)      # half of the way from the default to EQ, so half of the extra cost; the other half pays for repeating the lowest 5% (the mix, put together from MX and U512)
MODES=os.environ.get("MODES","U128,U256,EQ,U512,G").split(","); MODES+=["MX"] if "EQ" in MODES and "MX" not in MODES else []; eff=lambda m:EQ[eng] if m=="EQ" else MX[eng] if m=="MX" else int(m[1:])
def one(q,ef,k=10):
    """returns (ids, cosine similarities) best first, through the public client; ef=None is the engine default"""
    if eng=="qdrant":
        r=e.c.query_points("bench",query=q.tolist(),limit=k,search_params=e.m.SearchParams(hnsw_ef=ef) if ef else None).points; return [p.id for p in r],[p.score for p in r]
    if eng=="pgvector":
        if ef: e.conn.execute(f"SET hnsw.ef_search = {ef}")
        r=e.conn.execute("SELECT id, 1-(embedding <=> %s) FROM bench ORDER BY embedding <=> %s LIMIT %s",(q,q,k)).fetchall()
        if ef: e.conn.execute("RESET hnsw.ef_search")
        return [x[0] for x in r],[float(x[1]) for x in r]
    if eng=="milvus":
        r=e.c.search("bench",data=[q.tolist()],limit=k,output_fields=["id"],**({"search_params":{"params":{"ef":ef}}} if ef else {}))[0]; return [h["id"] for h in r],[float(h["distance"]) for h in r]
    if eng=="weaviate":     # effort is a collection setting here (used for the U modes, see run); for one query it is 8 x the results asked for, at most 500, so the guard asks for 64 results and keeps k
        from weaviate.classes.query import MetadataQuery
        r=e.col.query.near_vector(near_vector=q.tolist(),limit=64 if ef else k,return_properties=["i"],return_metadata=MetadataQuery(distance=True)).objects[:k]; return [int(o.properties["i"]) for o in r],[1-float(o.metadata.distance) for o in r]
    if eng=="chroma":       # effort is fixed at creation; asking for more results raises it for one query, then keep k. Default space is squared L2
        r=e.col.query(query_embeddings=[q.tolist()],n_results=ef or k,include=["distances"]); return [int(x) for x in r["ids"][0][:k]],[1-float(d)/2 for d in r["distances"][0][:k]]
out={}; meta={"engine":eng,"emb":emb,"build":btag,"n_docs":len(ids),"load_s":round(load,1),"index_info":str(getattr(e,"index_info",None))[:600],"lat_ms":{},"thr":None}
def run(qn,Q,mode,thr=None):
    wv=eng=="weaviate" and mode[0] in "UEM"
    if wv: e.col.config.update(vector_config=e.R.Vectors.update(name="default",vector_index_config=e.R.VectorIndex.hnsw(ef=min(500,eff(mode))))); time.sleep(2)
    n=len(Q); I=np.full((n,10),-1,np.int32); S=np.full((n,10),-9,np.float32); L=np.zeros(n,np.float32); F=np.zeros(n,bool)
    for j,q in enumerate(Q):
        t=time.perf_counter(); a,s=one(q,None if mode in("D","G") or wv else eff(mode))
        if mode=="G" and (not s or s[0]<thr): F[j]=True; a,s=one(q,HI)
        L[j]=1000*(time.perf_counter()-t); I[j,:len(a)]=a; S[j,:len(s)]=s
    out.update({f"{qn}_{mode}_I":I,f"{qn}_{mode}_S":S,f"{qn}_{mode}_L":L}); 
    if mode=="G": out[f"{qn}_G_F"]=F
    meta["lat_ms"][f"{qn}_{mode}"]={"mean":round(float(L.mean()),3),"p50":round(float(np.median(L)),3),"p95":round(float(np.percentile(L,95)),3),"p99":round(float(np.percentile(L,99)),3)}
    if mode=="G": meta["lat_ms"][f"{qn}_{mode}"]["flagged%"]=round(100*float(F.mean()),2)
    if wv: e.col.config.update(vector_config=e.R.Vectors.update(name="default",vector_index_config=e.R.VectorIndex.hnsw(ef=-1))); time.sleep(1)
    print(qn,mode,meta["lat_ms"][f"{qn}_{mode}"],flush=True)
for q in next(iter(QS.values()))[:200]: one(q,None); one(q,HI)          # warm-up, discarded
rng=np.random.default_rng(0); cals={}
for qn,Q in QS.items():
    n=len(Q); c=np.zeros(n,bool); c[rng.permutation(n)[:n//2]]=True; cals[qn]=c; out[f"{qn}_cal"]=c      # threshold is set on this half of the same workload, no labels needed
for qn,Q in QS.items():
    run(qn,Q,"D")
    thr=float(np.quantile(out[f"{qn}_D_S"][cals[qn],0],.10)); meta["thr"]=(meta["thr"] or {})|{qn:thr}; print(qn,"threshold (10% quantile of best score on the calibration half)",round(thr,4),flush=True)
    for m in MODES: run(qn,Q,m,thr if m=="G" else None)
    np.savez_compressed(fn+".part.npz",**out)
np.savez_compressed(fn+".npz",**out); json.dump(meta,open(fn+".json","w"),indent=1); os.path.exists(fn+".part.npz") and os.remove(fn+".part.npz"); print("GUARD_RUN_DONE",fn,flush=True)
