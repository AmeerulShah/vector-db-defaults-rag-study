"""Keyword search as the second search. Full-text index of the NQ passages (SQLite FTS5, BM25 with its default parameters, Porter stemming), then the ten best passages for every NQ question that a guard would repeat (best default score in the lowest 10%) or that failed.
Usage: kw_search.py index | search <engine> -> data/nq/fts5.db, results/phaseV/kw_<engine>.npz"""
import json, os, re, sqlite3, sys, time
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); DB=f"{B}/data/nq/fts5.db"; V=f"{B}/results/phaseV"
STOP=set("a an and are as at be been but by can could did do does for from had has have how i if in into is it its of on or our s so t than that the their them then there these they this those to was we were what when where which while who whom whose why will with would you your".split())
if sys.argv[1]=="index":
    from datasets import load_dataset
    if os.path.exists(DB): os.remove(DB)
    c=load_dataset("BeIR/nq","corpus",split="corpus"); d=sqlite3.connect(DB); d.execute("PRAGMA journal_mode=OFF"); d.execute("PRAGMA synchronous=OFF"); d.execute("CREATE VIRTUAL TABLE t USING fts5(x, content='', tokenize='porter unicode61')"); t=time.time()
    for s in range(0,len(c),20000):
        b=c[s:s+20000]; d.executemany("INSERT INTO t(rowid,x) VALUES(?,?)",((s+i+1,(a+" "+x)) for i,(a,x) in enumerate(zip(b["title"],b["text"])))); d.commit()
        if (s//20000)%20==0: print(s,round(time.time()-t),"s",flush=True)
    d.execute("INSERT INTO t(t) VALUES('optimize')"); d.commit(); d.close(); print("FTS_DONE",round(time.time()-t),"s",os.path.getsize(DB)//10**6,"MB",flush=True)
else:
    from multiprocessing import Pool
    e=sys.argv[2]; z=np.load(f"{V}/bge-small__{e}__v1.npz"); X=np.load(f"{B}/results/phaseT/exact_bge-small.npz")["nq_I"][:,:10]; h=np.array([len(set(a.tolist())&set(b.tolist())) for a,b in zip(z["nq_D_I"],X)]); fl=z["nq_G_F"]; rows=json.load(open(f"{B}/data/qsets/nq.json")); todo=np.where(fl|(h<=5))[0]; t=time.time()
    def one(j):
        w=[x for x in re.findall(r"[a-z0-9]+",rows[j]["q"].lower()) if x not in STOP] or re.findall(r"[a-z0-9]+",rows[j]["q"].lower()); d=sqlite3.connect(f"file:{DB}?mode=ro",uri=True); s=time.perf_counter(); r=d.execute("SELECT rowid-1, bm25(t) FROM t WHERE t MATCH ? ORDER BY bm25(t) LIMIT 10",(" OR ".join(f'"{x}"' for x in dict.fromkeys(w)),)).fetchall(); d.close(); return j,[a for a,_ in r],[-b for _,b in r],1000*(time.perf_counter()-s)
    I=np.full((len(rows),10),-1,np.int32); S=np.zeros((len(rows),10),np.float32); L=np.zeros(len(rows),np.float32)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(5) as p:
        for k,(j,a,b,ms) in enumerate(p.imap_unordered(one,[int(x) for x in todo],chunksize=4)):
            I[j,:len(a)]=a; S[j,:len(b)]=b; L[j]=ms
            if k%100==0: print(k,"of",len(todo),round(time.time()-t),"s",flush=True)
    np.savez_compressed(f"{V}/kw_{e}.npz",I=I,S=S,ms=L,todo=todo,flagged=fl); print("KW_DONE",e,len(todo),"median ms",float(np.median(L[todo])),flush=True)
