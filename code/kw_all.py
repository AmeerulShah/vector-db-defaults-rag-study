"""Keyword search for every NQ question: SQLite FTS5 (BM25, default parameters, Porter stemming), the ten best passages. The index is built by kw_search.py. -> results/phaseV/kw_all.npz"""
import json, os, re, sqlite3, sys, time
import numpy as np
import multiprocessing as mp
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); DB=f"{B}/data/nq/fts5.db"; V=f"{B}/results/phaseV"
STOP=set("a an and are as at be been but by can could did do does for from had has have how i if in into is it its of on or our s so t than that the their them then there these they this those to was we were what when where which while who whom whose why will with would you your".split())
rows=json.load(open(f"{B}/data/qsets/nq.json"))
def one(j):
    a=re.findall(r"[a-z0-9]+",rows[j]["q"].lower()); w=[x for x in a if x not in STOP] or a; d=sqlite3.connect(f"file:{DB}?mode=ro",uri=True); s=time.perf_counter()
    r=d.execute("SELECT rowid-1, bm25(t) FROM t WHERE t MATCH ? ORDER BY bm25(t) LIMIT 10",(" OR ".join(f'"{x}"' for x in dict.fromkeys(w)),)).fetchall(); d.close(); return j,[a for a,_ in r],[-b for _,b in r],1000*(time.perf_counter()-s)
if __name__=="__main__":
    n=len(rows); t=time.time(); I=np.full((n,10),-1,np.int32); S=np.zeros((n,10),np.float32); L=np.zeros(n,np.float32)
    with mp.get_context("fork").Pool(4) as p:
        for k,(j,a,b,ms) in enumerate(p.imap_unordered(one,range(n),chunksize=8)):
            I[j,:len(a)]=a; S[j,:len(b)]=b; L[j]=ms
            if k%500==0: print(k,"of",n,round(time.time()-t),"s",flush=True)
    np.savez_compressed(f"{V}/kw_all.npz",I=I,S=S,ms=L); print("KWALL_DONE",n,"median ms",float(np.median(L)),flush=True)
