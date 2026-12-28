"""One search call per product for timing and load tests, through the public client. effort=None is the default of the product.
Client(engine).one(q, effort) -> (ids, best score). Per-query effort: Qdrant, pgvector (second connection with the higher setting) and Milvus take it as a parameter; Chroma gets it by asking for `effort` results and keeping ten, Weaviate by asking for 64 (effort = 8 x results, at most 500).
Client(engine).uniform(effort) sets the effort for every search instead: a collection setting in Weaviate and (where it takes effect) in Chroma, a session setting in pgvector."""
import os
import numpy as np
class Client:
    def __init__(s,eng):
        s.eng=eng; s.u=None
        if eng=="qdrant":
            import httpx; from qdrant_client import QdrantClient, models; s.c=QdrantClient(url="http://127.0.0.1:6333",timeout=600,check_compatibility=False,limits=httpx.Limits(max_connections=None,max_keepalive_connections=0 if os.environ.get("QD_NEWCON") else 4)); s.m=models      # reuse connections: the client opens a new one for every search on a local server, which exhausts the ports under load
        if eng=="pgvector":
            import psycopg; from pgvector.psycopg import register_vector; s.con=lambda ef:s._pg(psycopg,register_vector,ef); s.c=s.con(None); s.hi={}
        if eng=="milvus":
            from pymilvus import MilvusClient; s.c=MilvusClient(uri="http://127.0.0.1:19530")
        if eng=="weaviate":
            import weaviate; from weaviate.classes.query import MetadataQuery; from weaviate.classes.config import Reconfigure; s.c=weaviate.connect_to_local(port=8080,grpc_port=50051); s.col=s.c.collections.get(os.environ.get("COLL","Bench")); s.md=MetadataQuery(distance=True); s.R=Reconfigure
        if eng=="chroma":
            import chromadb; s.c=chromadb.HttpClient(host="127.0.0.1",port=8000); s.col=s.c.get_collection("bench"); s.mod=None
    def _pg(s,psycopg,reg,ef):
        c=psycopg.connect("postgresql://postgres:bench@127.0.0.1:5432/postgres",autocommit=True); reg(c)
        if ef: c.execute(f"SET hnsw.ef_search = {int(ef)}")
        return c
    def uniform(s,ef):
        s.u=ef
        if s.eng=="weaviate": s.col.config.update(vector_config=s.R.Vectors.update(name="default",vector_index_config=s.R.VectorIndex.hnsw(ef=min(500,ef) if ef else -1)))
        if s.eng=="chroma" and s.mod: s.col.modify(configuration={"hnsw":{"ef_search":ef or 100}})
        if s.eng=="pgvector" and ef and ef not in s.hi: s.hi[ef]=s.con(ef)
    def one(s,q,ef=None,k=10):
        e=ef or s.u
        if s.eng=="qdrant": r=s.c.query_points("bench",query=q.tolist(),limit=k,search_params=s.m.SearchParams(hnsw_ef=e) if e else None).points; return [p.id for p in r],r[0].score
        if s.eng=="pgvector":
            if e and e not in s.hi: s.hi[e]=s.con(e)
            r=(s.hi[e] if e else s.c).execute("SELECT id, 1-(embedding <=> %s) FROM bench ORDER BY embedding <=> %s LIMIT %s",(q,q,k)).fetchall(); return [x[0] for x in r],float(r[0][1])
        if s.eng=="milvus": r=s.c.search("bench",data=[q.tolist()],limit=k,output_fields=["id"],**({"search_params":{"params":{"ef":e}}} if e else {}))[0]; return [h["id"] for h in r],float(r[0]["distance"])
        if s.eng=="weaviate": r=s.col.query.near_vector(near_vector=q.tolist(),limit=64 if ef else k,return_properties=["i"],return_metadata=s.md).objects[:k]; return [int(o.properties["i"]) for o in r],1-float(r[0].metadata.distance)
        if s.eng=="chroma": r=s.col.query(query_embeddings=[q.tolist()],n_results=(ef or (k if s.mod else s.u) or k),include=["distances"]); return [int(x) for x in r["ids"][0][:k]],1-float(r["distances"][0][0])/2
    def close(s):
        try: s.c.close()
        except Exception: pass
