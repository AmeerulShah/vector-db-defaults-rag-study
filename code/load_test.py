"""Load test on a loaded database: 1 and 16 clients send NQ questions back to back for a fixed time, two rounds with rotated order of the settings. Modes: default, guard (default search, then a second search with effort 512 when the best score is below the stored threshold), effort 128, 256 or 512 for every search.
Usage: load_test.py <emb> <engine> <build_tag> -> results/phaseV/load_<emb>__<engine>__<tag>.json (searches per second, median, p95, p99 of the time per question)"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); O=f"{B}/results/phaseV"; HI=512; SEC=float(os.environ.get("SEC","15"))
def work(eng,qf,thr,mode,w,bar,q_,mod):
    from vclient import Client
    Q=np.load(qf); c=Client(eng); c.mod=mod; c.u=None if mode in ("D","G") else int(mode[1:]); o=np.random.default_rng(100+w).permutation(len(Q))
    for i in o[:20]: c.one(Q[i]); c.one(Q[i],HI if mode[0] in "GM" else None)
    bar.wait(); t0=time.perf_counter(); L=[]; F=0; j=0
    while time.perf_counter()-t0<SEC:
        q=Q[o[j%len(o)]]; j+=1; t=time.perf_counter(); _,s=c.one(q)
        if mode[0] in "GM" and s<thr: c.one(q,HI); F+=1      # M<effort>: this effort for every search, and the guard on top
        L.append(1000*(time.perf_counter()-t))
    q_.put((len(L),time.perf_counter()-t0,F,np.array(L,np.float32)))
if __name__=="__main__":
    from vclient import Client
    emb,eng,tag=sys.argv[1:4]; thr=json.load(open(f"{O}/{emb}__{eng}__{tag}.json"))["thr"]["nq"]; qf=f"{B}/data/qsets/nq__{emb}.npy"; ctx=mp.get_context("spawn"); out={"engine":eng,"build":tag,"seconds":SEC,"threshold":thr,"load_avg_start":os.getloadavg(),"runs":{}}; adm=Client(eng); mod=json.loads(os.environ.get("CHROMA_MOD","false")); adm.mod=mod
    M=["D","G","U128","U256","U512"]; RD=int(os.environ.get("ROUNDS","2")); acc={}
    for n in ((1,16) if RD>1 else (16,)):
        for rd in range(RD):                    # settings in rotated order, so that slow periods do not hit always the same one
            for m in M[2*rd:]+M[:2*rd]:
                if eng in ("weaviate","chroma"): adm.uniform(None if m in ("D","G") else int(m[1:])); time.sleep(4)
                bar=ctx.Barrier(n); q_=ctx.Queue(); P=[ctx.Process(target=work,args=(eng,qf,thr,m,w+100*rd,bar,q_,mod)) for w in range(n)]; [p.start() for p in P]; R=[q_.get(timeout=600) for _ in P]; [p.join() for p in P]; acc.setdefault((n,m),[]).append(R); print(eng,n,m,"round",rd,"per second %.0f"%sum(r[0]/r[1] for r in R),flush=True)
    for (n,m),Q in acc.items():
        R=[r for q in Q for r in q]; L=np.concatenate([r[3] for r in R]); r={"clients":n,"searches":int(sum(r[0] for r in R)),"per_second":float(np.mean([sum(r[0]/r[1] for r in q) for q in Q])),"per_second by round":[float(sum(r[0]/r[1] for r in q)) for q in Q],"mean":float(L.mean()),"p50":float(np.median(L)),"p95":float(np.percentile(L,95)),"p99":float(np.percentile(L,99)),"repeated%":100*sum(r[2] for r in R)/max(1,sum(r[0] for r in R))}; out["runs"][f"{n}|{m}"]=r; print(eng,n,m,{k:(round(v,2) if not isinstance(v,list) else [round(x) for x in v]) for k,v in r.items()},flush=True)
    if eng in ("weaviate","chroma"): adm.uniform(None)
    out["load_avg_end"]=os.getloadavg(); json.dump(out,open(f"{O}/load_{emb}__{eng}__{tag}.json","w"),indent=1); print("LOAD_DONE",eng,flush=True); os._exit(0)
