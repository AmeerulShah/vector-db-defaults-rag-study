"""The guard against more effort for all questions AT THE SAME COST, on one fresh default build per product (NQ, bge-small, 16 clients).
1. load the collection with default settings; 2. result lists with the default effort and with effort 512; threshold of the guard = 10% quantile of the best score on a random half of the questions;
3. load test: default, guard and a first guess for the effort; the time per search grows almost linearly with the effort, so the effort whose searches per second equal those of the guard is interpolated and then measured in three rounds with rotated order; 4. result list with this effort.
Everything goes through the public client of the product (vclient.py). In Weaviate the effort for all is a collection setting; in Chroma see CHROMA below. BUILD="32,200" builds a denser graph (pgvector). Usage: equal_cost.py <engine> <build_tag> <first guess> -> results/phaseV/bge-small__<engine>__<tag>.{npz,json}"""
import json, multiprocessing as mp, os, subprocess, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; QF=f"{B}/data/qsets/nq__bge-small.npy"; DEF=dict(pgvector=40,qdrant=100,milvus=16,chroma=100,weaviate=100); SEC=float(os.environ.get("SEC","15"))
if __name__=="__main__":
    from vclient import Client; from load_test import work
    eng,tag,x0=sys.argv[1],sys.argv[2],int(sys.argv[3]); LIM=int(sys.argv[4]) if len(sys.argv)>4 else 0; fn=f"{V}/bge-small__{eng}__{tag}"+(f"__n{LIM}" if LIM else "")
    if os.path.exists(fn+".npz"): print("exists",fn); sys.exit()
    X=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); X=X[:LIM] if LIM else X; Q=np.load(QF); n=len(Q); t=time.time()
    if not os.environ.get("NOLOAD"):
        from engines import ENGINES; e=ENGINES[eng](); e.load(list(range(len(X))),X,build=dict(zip(("m","efc"),map(int,os.environ["BUILD"].split(",")))) if os.environ.get("BUILD") else None)
    print(f"{fn}: load {time.time()-t:.0f}s",flush=True)
    if eng=="pgvector": import psycopg; k=psycopg.connect("postgresql://postgres:bench@127.0.0.1:5432/postgres"); print("index, table bytes",k.execute("SELECT pg_indexes_size('bench'), pg_table_size('bench')").fetchone(),flush=True); k.close(); c=Client(eng); c.mod=None; os.environ["SEC"]=str(SEC)
    def setall(ef):          # effort for all questions as a setting of the collection
        if eng=="weaviate": c.uniform(ef); time.sleep(3)
        if eng=="chroma" and setall.last!=ef:      # takes effect when the server opens the index: change the setting and restart the server (chroma_ef_test.py)
            c.col.modify(configuration={"hnsw":{"ef_search":ef or 100}}); time.sleep(1); subprocess.run(["docker","restart","vc"],capture_output=True)
            for _ in range(120):
                time.sleep(2)
                try: c.__init__("chroma"); c.mod=True; c.one(Q[0]); break
                except Exception: pass
            [c.one(q) for q in Q[:1500]]
        setall.last=ef
    setall.last=None
    def lists(ef,single=False):      # single=True: raise the effort for each search, as the guard does
        I=np.full((n,10),-1,np.int32); S=np.zeros(n,np.float32); L=np.zeros(n,np.float32)
        if ef and not single: setall(ef); c.u=ef
        for j,q in enumerate(Q): t=time.perf_counter(); r,s=c.one(q,ef if single else None); L[j]=1000*(time.perf_counter()-t); I[j,:len(r)]=r; S[j]=s
        c.u=None; setall(None) if ef and not single else None; return I,S,L
    for q in Q[:400]: c.one(q); c.one(q,512)
    o={}; I,S,L=lists(None); o["nq_D_I"],o["nq_D_S"]=I,S; cal=np.zeros(n,bool); cal[np.random.default_rng(0).permutation(n)[:n//2]]=True; thr=float(np.quantile(S[cal],.10)); I5,S5,_=lists(512,True); o["nq_U512_I"],o["nq_U512_S"],o["nq_cal"]=I5,S5,cal; print("lists ready, threshold",round(thr,4),flush=True)
    ctx=mp.get_context("spawn")
    def rate(m,sec,rd,thr=thr):
        os.environ["SEC"]=str(sec)
        if m[0]=="U": setall(int(m[1:]))      # M<effort> (pgvector, Qdrant, Milvus): the mix, this effort for every search and the lowest 5% repeated
        elif eng in ("weaviate","chroma"): setall(None)
        bar=ctx.Barrier(16); q_=ctx.Queue(); P=[ctx.Process(target=work,args=(eng,QF,thr,m,w+100*rd,bar,q_,bool(eng=="chroma"))) for w in range(16)]; [p.start() for p in P]; R=[q_.get(timeout=300) for _ in P]; [p.join() for p in P]; lat=np.concatenate([r[3] for r in R]); return sum(r[0]/r[1] for r in R),float(lat.mean()),float(np.percentile(lat,99)),100*sum(r[2] for r in R)/sum(r[0] for r in R)
    d0=DEF[eng]; a=rate("D",min(8,SEC),0); g=rate("G",min(8,SEC),0); u=rate(f"U{x0}",min(8,SEC),0); print("first pass: default %.0f, guard %.0f, effort %d %.0f searches/s"%(a[0],g[0],x0,u[0]),flush=True); runs=[]; ef=x0
    for tr in range(3):
        slope=(1/u[0]-1/a[0])/(ef-d0); ef=int(np.clip(round(d0+(1/g[0]-1/a[0])/slope),d0+1,512)) if slope>0 else ef; M=["D","G",f"U{ef}","U512"]; e1=int(round((d0+ef)/2)); t5=None
        if eng in ("pgvector","qdrant","milvus"): IM,SM,_=lists(e1,True); t5=float(np.quantile(SM[cal],.05)); M.append(f"M{e1}")
        acc={m:[] for m in M}
        for rd in range(3):
            for m in M[rd:]+M[:rd]: acc[m].append(rate(m,SEC,rd+10*tr,t5 if m[0]=="M" else thr))      # rotated order, so that a slow period does not always hit the same setting
        mean=lambda m:float(np.mean([x[0] for x in acc[m]])); r=mean(M[2])/mean("G"); runs.append({"mix":None if t5 is None else {"effort":e1,"threshold":t5,"by round":[x[0] for x in acc[M[-1]]],"repeated%":float(np.mean([x[3] for x in acc[M[-1]]])),"p99 ms":float(np.mean([x[2] for x in acc[M[-1]]])),"per_second":mean(M[-1])},"effort":ef,"per_second":{k:mean(m) for k,m in zip(("default","guard","effort","effort 512"),M)},"by round":{k:[x[0] for x in acc[m]] for k,m in zip(("default","guard","effort","effort 512"),M)},"mean ms":{k:float(np.mean([x[1] for x in acc[m]])) for k,m in zip(("default","guard","effort","effort 512"),M)},"p99 ms":{k:float(np.mean([x[2] for x in acc[m]])) for k,m in zip(("default","guard","effort","effort 512"),M)},"repeated%":float(np.mean([x[3] for x in acc["G"]]))}); print("try",tr,json.dumps(runs[-1]["per_second"]),"mix",runs[-1]["mix"] and round(runs[-1]["mix"]["per_second"]),"effort",ef,"ratio %.3f"%r,flush=True)
        if abs(r-1)<=.05: break
        a,g,u=(mean("D"),),(mean("G"),),(mean(M[2]),)
    best=min(runs,key=lambda x:abs(x["per_second"]["effort"]/x["per_second"]["guard"]-1)); ef=best["effort"]; IE,SE,_=lists(ef); o["nq_EQ_I"],o["nq_EQ_S"]=IE,SE
    if best["mix"]: IM,SM,_=lists(best["mix"]["effort"],True); o["nq_MX_I"],o["nq_MX_S"]=IM,SM
    ei=np.load(f"{B}/results/phaseT/exact_bge-small.npz")["nq_I"][:,:10]; hit=lambda I:np.array([len(set(x.tolist())&set(y.tolist())) for x,y in zip(I,ei)]); fl=S<thr; G=np.where(fl[:,None],I5,I); st=lambda I:(lambda h:{"recall":float(h.mean()/10),"fail%":100*float((h<=5).mean()),"zero%":100*float((h==0).mean())})(hit(I)); res={"default":st(I),"guard":st(G),"same cost":st(IE),"effort 512":st(I5)}; print(eng,json.dumps(res),flush=True)
    np.savez_compressed(fn+".npz",**o); json.dump({"engine":eng,"build":tag,"n_docs":len(X),"threshold":thr,"repeated%":100*float(fl.mean()),"effort at the same cost":ef,"tries":runs,"used":best,"quality":res},open(fn+".json","w"),indent=1); print("EQUAL_COST_DONE",eng,flush=True); os._exit(0)
