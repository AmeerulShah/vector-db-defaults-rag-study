"""Guard, uniform effort and mix at the same measured cost, for any embedding model (general version of equal_cost.py). One fresh default build per product; 16 clients send the NQ questions of that model.
1. load the collection with default settings; 2. result lists with the default effort and with effort 512 for one search at a time; threshold of the guard = 10% quantile of the best score on a random half of the NQ questions;
3. load test in rounds with rotated order: default, guard, uniform effort, effort 512, and the mix (half of the way from the default to the uniform effort for every search, and the lowest 5% repeated). The uniform effort is adjusted until its searches per second are within 5% of those of the guard (at most three tries);
4. result lists of the uniform effort and of the mix, for all three question sets. The mix is fixed in advance, nothing is chosen by its results.
In Weaviate and Chroma the effort for every search is a setting of the collection (in Chroma it takes effect after a restart of the server), and a single search gets more effort by asking for more results.
Usage: EMB=minilm equal_cost2.py <engine> <build_tag> <first guess> [limit_docs] -> results/phaseV/<emb>__<engine>__<tag>.{npz,json}"""
import json, multiprocessing as mp, os, queue, subprocess, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; EMB=os.environ.get("EMB","minilm"); QF=f"{B}/data/qsets/nq__{EMB}.npy"; DEF=dict(pgvector=40,qdrant=100,milvus=16,chroma=100,weaviate=100); SEC=float(os.environ.get("SEC","15")); BOX=os.environ.get("BOX","vc")
if __name__=="__main__":
    from vclient import Client; from load_test import work
    eng,tag,x0=sys.argv[1],sys.argv[2],int(sys.argv[3]); LIM=int(sys.argv[4]) if len(sys.argv)>4 else 0; fn=f"{V}/{EMB}__{eng}__{tag}"+(f"__n{LIM}" if LIM else "")
    if os.path.exists(fn+".npz"): print("exists",fn); sys.exit()
    X=np.load({"bge-small":f"{B}/data/nq/corpus.npy"}.get(EMB,f"{B}/data/nq__{EMB}/corpus.npy"),mmap_mode="r"); X=X[:LIM] if LIM else X; QS={q:np.load(f"{B}/data/qsets/{q}__{EMB}.npy") for q in ("nq","triviaqa","popqa")}
    if LIM: QS={q:v[:300] for q,v in QS.items()}
    Q=QS["nq"]; t=time.time()
    from engines import ENGINES; e=ENGINES[eng](); e.load(list(range(len(X))),X,build=None); print(f"{fn}: load {time.time()-t:.0f}s",flush=True); open("/tmp/timing_now","w").close()      # everything else on this computer waits while this file exists
    c=Client(eng); c.mod=None; os.environ["SEC"]=str(SEC); coll=eng in ("weaviate","chroma"); last=[None]
    def setall(ef):          # effort for every search as a setting of the collection
        if eng=="weaviate" and last[0]!=ef: c.col.config.update(vector_config=c.R.Vectors.update(name="default",vector_index_config=c.R.VectorIndex.hnsw(ef=-1,dynamic_ef_min=min(500,ef) if ef else 100,dynamic_ef_max=500,dynamic_ef_factor=8))); time.sleep(3)      # the lower limit of the dynamic effort (default 100), so that one search can still ask for 64 results and get 500
        if eng=="chroma" and last[0]!=ef:
            c.col.modify(configuration={"hnsw":{"ef_search":ef or 100}}); time.sleep(1); subprocess.run(["docker","restart",BOX],capture_output=True)
            for _ in range(180):
                time.sleep(2)
                try: c.__init__("chroma"); c.mod=True; c.one(Q[0]); break
                except Exception: pass
            [c.one(q) for q in Q[:1500]]
        last[0]=ef
    def lists(A,ef,single):          # single=True: more effort for one search, as the guard does; otherwise the current setting of the collection
        I=np.full((len(A),10),-1,np.int32); S=np.zeros((len(A),1),np.float32)
        for j,q in enumerate(A): r,s=c.one(q,ef if single else None); I[j,:len(r)]=r; S[j]=s
        return I,S
    def every(A,ef):
        if coll: setall(ef); return lists(A,None,False)
        return lists(A,ef,True)
    for q in Q[:200]: c.one(q); c.one(q,512)
    o={}; half={}
    for k,A in QS.items():
        o[f"{k}_D_I"],o[f"{k}_D_S"]=lists(A,None,False); o[f"{k}_U512_I"],o[f"{k}_U512_S"]=lists(A,512,True); h=np.zeros(len(A),bool); h[np.random.default_rng(0).permutation(len(A))[:len(A)//2]]=True; half[k]=h; o[f"{k}_cal"]=h
    thr=float(np.quantile(o["nq_D_S"][half["nq"],0],.10)); print("lists ready, threshold",round(thr,4),flush=True); ctx=mp.get_context("spawn")
    def rate(m,sec,rd,thr):
        os.environ["SEC"]=str(sec)
        if coll: setall(int(m[1:]) if m[0] in "UM" else None)
        for _ in range(4):      # a test that a pause of the computer has cut is repeated
            bar=ctx.Barrier(16); q_=ctx.Queue(); P=[ctx.Process(target=work,args=(eng,QF,thr,m,w+100*rd,bar,q_,bool(eng=="chroma"))) for w in range(16)]; t0=time.time(); [p.start() for p in P]
            try: R=[q_.get(timeout=300) for _ in P]; [p.join(30) for p in P]
            except queue.Empty: R=[]
            [p.kill() for p in P if p.is_alive()]
            if len(R)==16 and max(r[1] for r in R)<sec+5: break
            print("repeat",m,"after",round(time.time()-t0),"s",flush=True); time.sleep(20)
        lat=np.concatenate([r[3] for r in R]); return sum(r[0]/r[1] for r in R),float(lat.mean()),float(np.percentile(lat,99)),100*sum(r[2] for r in R)/sum(r[0] for r in R)
    d0=DEF[eng]; a=rate("D",min(8,SEC),0,thr); g=rate("G",min(8,SEC),0,thr); u=rate(f"U{x0}",min(8,SEC),0,thr); print("first pass: default %.0f, guard %.0f, effort %d %.0f searches/s"%(a[0],g[0],x0,u[0]),flush=True); runs=[]; ef=x0; N_=("default","guard","effort","effort 512","mix")
    for tr in range(int(os.environ.get("TRIES","3"))):
        slope=(1/u[0]-1/a[0])/(ef-d0); ef=int(np.clip(round(d0+(1/g[0]-1/a[0])/slope),d0+1,500 if eng=="weaviate" else 512)) if slope>0 else ef; e1=int(round((d0+ef)/2)); IM,SM=every(Q,e1); t5=float(np.quantile(SM[half["nq"],0],.05)); M=["D","G",f"U{ef}","U512",f"M{e1}"]; acc={m:[] for m in M}
        for rd in range(3):
            for m in M[rd:]+M[:rd]: acc[m].append(rate(m,SEC,rd+10*tr,t5 if m[0]=="M" else thr))      # rotated order, so that a slow period does not always hit the same setting
        f=lambda i:{k:float(np.mean([x[i] for x in acc[m]])) for k,m in zip(N_,M)}; runs.append({"effort":ef,"mix effort":e1,"mix threshold":t5,"per_second":f(0),"mean ms":f(1),"p99 ms":f(2),"repeated%":f(3),"by round":{k:[x[0] for x in acc[m]] for k,m in zip(N_,M)}}); r=runs[-1]["per_second"]["effort"]/runs[-1]["per_second"]["guard"]; print("try",tr,json.dumps({k:round(v) for k,v in runs[-1]["per_second"].items()}),"effort",ef,"mix",e1,"ratio %.3f"%r,flush=True)
        if abs(r-1)<=.05: break
        p=runs[-1]["per_second"]; a,g,u=(p["default"],),(p["guard"],),(p["effort"],)
    best=min(runs,key=lambda x:abs(x["per_second"]["effort"]/x["per_second"]["guard"]-1))
    for nm,ef in (("EQ",best["effort"]),("MX",best["mix effort"])):
        for k,A in QS.items(): o[f"{k}_{nm}_I"],o[f"{k}_{nm}_S"]=every(A,ef)
    np.savez_compressed(fn+".npz",**o); json.dump({"engine":eng,"emb":EMB,"build":tag,"n_docs":len(X),"threshold":thr,"tries":runs,"used":best},open(fn+".json","w"),indent=1); print("EQUAL_COST_DONE",eng,json.dumps(best["per_second"]),flush=True); os.path.exists("/tmp/timing_now") and os.remove("/tmp/timing_now"); os._exit(0)
