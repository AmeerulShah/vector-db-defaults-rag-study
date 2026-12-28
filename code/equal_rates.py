"""Do the guard and the uniform effort cost the same on every question set? equal_cost.py found the uniform effort of the same cost with the NQ questions; here the rates of both are measured with the questions of every set.
One fresh default build per product and collection; 16 clients send the questions of one set back to back; settings: default, guard (the 10% of the searches with the lowest best score are repeated with effort 512; the threshold is the 10% quantile on a random half of this set) and the uniform effort of the same cost (EQ); four rounds of 15 s (seven in Weaviate, whose rates vary most; three in the first runs with pgvector and Milvus); the sets follow one another; before a set is timed, each of its questions is searched once by default and once with effort 512, and the first round is not used. The settings of a collection (Weaviate, Chroma) change between two blocks per round, and the order of the blocks rotates.
Usage: equal_rates.py <bge-small|marco> <engine> [limit_docs] -> results/phaseV/rates_<emb>__<engine>.json; the default results of the build -> ..__lists.npz"""
import json, multiprocessing as mp, os, queue, subprocess, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; SEC=float(os.environ.get("SEC","15")); BOX=os.environ.get("BOX","vc"); EQ=dict(qdrant=163,weaviate=306,chroma=157,milvus=80,pgvector=115); RP=os.environ.get("RP","")      # UEF=<effort> RP=<prefix of the result file>: the same with another uniform effort
if os.environ.get("UEF"): EQ={k:int(os.environ["UEF"]) for k in EQ}
if __name__=="__main__":
    from vclient import Client; from load_test import work
    emb,eng=sys.argv[1:3]; LIM=int(sys.argv[3]) if len(sys.argv)>3 else 0; fn=f"{V}/{RP}rates_{emb}__{eng}"+(f"__pilot{LIM}" if LIM else "")+".json"
    if os.path.exists(fn): print("exists",fn); sys.exit()
    X=np.load({"bge-small":f"{B}/data/nq/corpus.npy","marco":f"{B}/data/marco/corpus.npy"}[emb],mmap_mode="r"); X=X[:LIM] if LIM else X; NS=("marco",) if emb=="marco" else ("nq","triviaqa","popqa"); QF={q:f"{B}/data/qsets/{q}__{emb}.npy" for q in NS}; QS={q:np.load(f) for q,f in QF.items()}; t=time.time()
    from engines import ENGINES; e=ENGINES[eng](); e.load(list(range(len(X))),X,build=None); print(f"{fn}: load {time.time()-t:.0f}s",flush=True); open("/tmp/timing_now","w").close()      # everything else on this computer waits while this file exists
    c=Client(eng); c.mod=None; os.environ["SEC"]=str(SEC); last=[None]; ef=EQ[eng]; Q0=QS[NS[0]]; now=[Q0]
    def setall(x):          # effort for every search as a setting of the collection (see equal_cost2.py)
        if eng=="weaviate" and last[0]!=x: c.col.config.update(vector_config=c.R.Vectors.update(name="default",vector_index_config=c.R.VectorIndex.hnsw(ef=-1,dynamic_ef_min=min(500,x) if x else 100,dynamic_ef_max=500,dynamic_ef_factor=8))); time.sleep(3); [c.one(q) for q in now[0][:1500]]      # searches are slower right after a change of the setting
        if eng=="chroma" and last[0]!=x:
            c.col.modify(configuration={"hnsw":{"ef_search":x or 100}}); time.sleep(1); subprocess.run(["docker","restart",BOX],capture_output=True)
            for _ in range(180):
                time.sleep(2)
                try: c.__init__("chroma"); c.mod=True; c.one(Q0[0]); break
                except Exception: pass
            [c.one(q) for q in now[0]]; [c.one(q,512) for q in now[0][:500]]
        last[0]=x
    for q in Q0[:200]: c.one(q); c.one(q,512)
    thr={}; lists={}
    for k,A in QS.items(): r_=[c.one(q) for q in A]; s=np.array([x[1] for x in r_]); I_=np.full((len(A),10),-1,np.int32); [I_.__setitem__((j,slice(0,len(x[0][:10]))),x[0][:10]) for j,x in enumerate(r_)]; lists[f"{k}_D_I"]=I_; h=np.random.default_rng(0).permutation(len(A))[:len(A)//2]; thr[k]=float(np.quantile(s[h],.10))
    np.savez_compressed(fn[:-5]+"__lists.npz",**lists)      # default results of this fresh build
    print("thresholds",{k:round(v,4) for k,v in thr.items()},flush=True); ctx=mp.get_context("spawn"); acc={}
    def rate(k,m,rd):
        for _ in range(4):      # a test that a pause of the computer has cut is repeated
            bar=ctx.Barrier(16); q_=ctx.Queue(); P=[ctx.Process(target=work,args=(eng,QF[k],thr[k],m,w+100*rd,bar,q_,bool(eng=="chroma"))) for w in range(16)]; t0=time.time(); [p.start() for p in P]
            try: R=[q_.get(timeout=300) for _ in P]; [p.join(30) for p in P]
            except queue.Empty: R=[]
            [p.kill() for p in P if p.is_alive()]
            if len(R)==16 and max(r[1] for r in R)<SEC+5: break
            print("repeat",k,m,"after",round(time.time()-t0),"s",flush=True); time.sleep(20)
        lat=np.concatenate([r[3] for r in R]); x=(sum(r[0]/r[1] for r in R),float(lat.mean()),float(np.percentile(lat,99)),100*sum(r[2] for r in R)/sum(r[0] for r in R)); acc.setdefault(k,{}).setdefault(m,[]).append(x); print(k,m,rd,round(x[0]),flush=True)
    U=f"U{ef}"
    for k in NS:      # one set after the other: with three sets in turn, the passages that a set reads did not stay in memory in every product
        now[0]=QS[k]; t=time.time(); [c.one(q) for q in QS[k]]; [c.one(q,512) for q in QS[k]]; print("warm-up",k,round(time.time()-t),"s",flush=True)      # what the searches read is in memory before the clock starts
        for rd in range(int(os.environ.get('ROUNDS','7' if eng=='weaviate' else '4'))):
            blocks=[("D","G"),(U,)]; blocks=blocks[::-1] if rd%2 else blocks
            for b in blocks:
                if eng in ("weaviate","chroma"): setall(ef if b[0]==U else None)
                [rate(k,m,rd) for m in (b[::-1] if rd%2 else b)]
        if eng in ("weaviate","chroma"): setall(None)
    N_={"D":"default","G":"guard",U:"uniform"}; o={"engine":eng,"emb":emb,"n_docs":len(X),"effort":ef,"thresholds":thr,"sets":{k:{N_[m]:{"per_second":float(np.mean([x[0] for x in v])),"by round":[x[0] for x in v],"mean ms":float(np.mean([x[1] for x in v])),"median per_second":float(np.median([x[0] for x in v[1:]])),"p99 ms":float(np.mean([x[2] for x in v])),"repeated%":float(np.mean([x[3] for x in v]))} for m,v in a.items()} for k,a in acc.items()}}
    json.dump(o,open(fn,"w"),indent=1); print("RATES_DONE",emb,eng,{k:{m:round(v["per_second"]) for m,v in a.items()}|{"uniform / guard":round(a["uniform"]["median per_second"]/a["guard"]["median per_second"],3)} for k,a in o["sets"].items()},flush=True); os.path.exists("/tmp/timing_now") and os.remove("/tmp/timing_now"); os._exit(0)
