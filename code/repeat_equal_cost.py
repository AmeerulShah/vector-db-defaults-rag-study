"""What does ONE repeated search cost under load? 16 clients, three rounds of 15 s in rotated order: default search; default search followed by a repeated search every time (guard with a threshold above every score); uniform effort 512 (Weaviate: 500) for every search.
Cost of a repeat = time per question with the repeat minus time per default search. In Qdrant, Milvus and pgvector also the guard, the uniform effort of the same cost and the mix. Usage: TAG=<build> repeat_equal_cost.py <engine> (collection already loaded) -> results/phaseV/repeat_cost_<engine>.json"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); V=f"{B}/results/phaseV"; QF=f"{B}/data/qsets/nq__bge-small.npy"
if __name__=="__main__":
    from vclient import Client; from load_test import work
    eng=sys.argv[1]; os.environ["SEC"]="15"; c=Client(eng); c.mod=False; ctx=mp.get_context("spawn"); acc={}
    def rate(m,thr,ef,rd):
        if eng in ("weaviate",): c.uniform(ef); time.sleep(3)
        bar=ctx.Barrier(16); q=ctx.Queue(); P=[ctx.Process(target=work,args=(eng,QF,thr,m,w+100*rd,bar,q,False)) for w in range(16)]; [p.start() for p in P]; R=[q.get(timeout=300) for _ in P]; [p.join() for p in P]; return sum(r[0]/r[1] for r in R)
    S=[("default","D",-9.,None),("default and repeat","G",9.,None),("uniform 512","D" if eng=="weaviate" else "U512",-9.,512)]
    if eng in ("qdrant","milvus","pgvector"):      # these take the effort per search: also the guard, the uniform effort of the same cost, and the mix of both (half of the extra cost each), with the thresholds of this build
        z=np.load(f"{V}/bge-small__{eng}__{os.environ.get('TAG','v5')}.npz"); h=z["nq_cal"]; EQ=dict(qdrant=163,milvus=80,pgvector=115)[eng]; MX=dict(qdrant=132,milvus=48,pgvector=78)[eng]
        S+=[("guard","G",float(np.quantile(z["nq_D_S"][h,0],.10)),None),("uniform same cost",f"U{EQ}",-9.,None)]+([("mix",f"M{MX}",float(np.quantile(z["nq_MX_S"][h,0],.05)),None)] if "nq_MX_S" in z.files else [])
    for rd in range(3):
        for nm,m,thr,ef in S[rd:]+S[:rd]: acc.setdefault(nm,[]).append(rate(m,thr,ef,rd)); print(rd,nm,round(acc[nm][-1]),flush=True)
    if eng=="weaviate": c.uniform(None)
    t={k:1000/float(np.mean(v)) for k,v in acc.items()}; o={"per second, by round":acc,"ms of server time per question":t,"ms per repeat":t["default and repeat"]-t["default"],"repeat / uniform 512":(t["default and repeat"]-t["default"])/t["uniform 512"]}; json.dump(o,open(f"{V}/repeat_cost_{eng}{'' if os.environ.get('TAG','v5')=='v5' else '_'+os.environ['TAG']}.json","w"),indent=1); print("REPEAT_COST",json.dumps(o),flush=True); os._exit(0)
