"""Vector engines. Each adapter: load(ids, X, build=None) then search(Q, k, ef=None) -> list of id lists.
build=None and ef=None mean the engine's documented default / quickstart settings; build={"m":..,"efc":..} and ef=int set matched HNSW parameters.
All engines receive the same float32 vectors in the same order; similarity is cosine (vectors are L2-normalized).
engines_v1.py is the version used for the first FiQA default/rebuild runs (defaults identical)."""
import time

class Exact:                       # ground truth: brute-force inner product (= cosine on normalized vectors)
    name = "exact"
    def load(self, ids, X, build=None):
        import faiss; self.ids = ids; self.ix = faiss.IndexFlatIP(X.shape[1]); self.ix.add(X)
    def search(self, Q, k, ef=None):
        _, I = self.ix.search(Q, k); return [[self.ids[j] for j in row] for row in I]

class Qdrant:                      # defaults: HNSW m=16, ef_construct=100; search hnsw_ef = server default
    name = "qdrant"
    def load(self, ids, X, build=None):
        from qdrant_client import QdrantClient, models
        self.m = models; self.c = QdrantClient(url="http://127.0.0.1:6333", timeout=600, check_compatibility=False); self.ids = ids
        if self.c.collection_exists("bench"): self.c.delete_collection("bench")
        hc = models.HnswConfigDiff(m=build["m"], ef_construct=build["efc"]) if build else None
        self.c.create_collection("bench", vectors_config=models.VectorParams(size=X.shape[1], distance=models.Distance.COSINE), hnsw_config=hc)
        for s in range(0, len(ids), 1000):
            self.c.upsert("bench", points=models.Batch(ids=list(range(s, min(s + 1000, len(ids)))), vectors=X[s:s + 1000].tolist()), wait=True)
        time.sleep(2)
        while self.c.get_collection("bench").status != models.CollectionStatus.GREEN: time.sleep(2)
    def search(self, Q, k, ef=None):
        sp = self.m.SearchParams(hnsw_ef=ef) if ef else None
        return [[self.ids[p.id] for p in self.c.query_points("bench", query=q.tolist(), limit=k, search_params=sp).points] for q in Q]

class PgVector:                    # quickstart: CREATE INDEX ... USING hnsw (embedding vector_cosine_ops); defaults m=16, ef_construction=64, hnsw.ef_search=40
    name = "pgvector"
    def load(self, ids, X, build=None):
        import psycopg
        from pgvector.psycopg import register_vector
        self.conn = psycopg.connect("postgresql://postgres:bench@127.0.0.1:5432/postgres", autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector"); register_vector(self.conn)
        self.conn.execute("DROP TABLE IF EXISTS bench"); self.conn.execute(f"CREATE TABLE bench (id int PRIMARY KEY, embedding vector({X.shape[1]}))")
        with self.conn.cursor().copy("COPY bench (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int4", "vector"])
            for i, v in enumerate(X): cp.write_row([i, v])
        w = f" WITH (m = {build['m']}, ef_construction = {build['efc']})" if build else ""
        self.conn.execute(f"CREATE INDEX ON bench USING hnsw (embedding vector_cosine_ops){w}"); self.ids = ids
    def search(self, Q, k, ef=None):
        self.conn.execute(f"SET hnsw.ef_search = {ef}" if ef else "RESET hnsw.ef_search")
        return [[self.ids[r[0]] for r in self.conn.execute("SELECT id FROM bench ORDER BY embedding <=> %s LIMIT %s", (q, k)).fetchall()] for q in Q]

class Chroma:                      # defaults: HNSW space l2, max_neighbors 16, ef_construction 100, ef_search 100 (Chroma 1.x)
    name = "chroma"
    def load(self, ids, X, build=None):
        import chromadb
        self.c = chromadb.HttpClient(host="127.0.0.1", port=8000); self.ids = ids; self.build = build; self.X = X
        self._create(build, ef=None)
    def _create(self, build, ef):
        try: self.c.delete_collection("bench")
        except Exception: pass
        cfg = None
        if build or ef:
            h = {"space": "cosine"}
            if build: h.update({"max_neighbors": build["m"], "ef_construction": build["efc"]})
            if ef: h["ef_search"] = ef
            cfg = {"hnsw": h}
        self.col = self.c.create_collection("bench", configuration=cfg) if cfg else self.c.create_collection("bench")
        for s in range(0, len(self.ids), 1000):
            self.col.add(ids=[str(i) for i in range(s, min(s + 1000, len(self.ids)))], embeddings=self.X[s:s + 1000].tolist())
        self.cur_ef = ef
    def search(self, Q, k, ef=None):
        if ef != self.cur_ef:      # Chroma fixes ef_search at collection creation in this API, so rebuild with the new value
            self._create(self.build, ef)
        out = []
        for s in range(0, len(Q), 64):
            out += [[self.ids[int(x)] for x in row] for row in self.col.query(query_embeddings=Q[s:s + 64].tolist(), n_results=k)["ids"]]
        return out

class Weaviate:                    # defaults: HNSW cosine, dynamic ef (-1), maxConnections and efConstruction per 1.36 defaults
    name = "weaviate"
    def load(self, ids, X, build=None):
        import weaviate
        from weaviate.classes.config import Configure, Reconfigure
        self.R = Reconfigure; self.c = weaviate.connect_to_local(port=8080, grpc_port=50051); self.ids = ids
        if self.c.collections.exists("Bench"): self.c.collections.delete("Bench")
        vic = Configure.VectorIndex.hnsw(max_connections=build["m"], ef_construction=build["efc"]) if build else None
        vc = Configure.Vectors.self_provided(vector_index_config=vic) if vic else Configure.Vectors.self_provided()
        self.col = self.c.collections.create("Bench", vector_config=vc)
        with self.col.batch.fixed_size(batch_size=1000) as b:
            for i, v in enumerate(X): b.add_object(properties={"i": i}, vector=v.tolist())
        assert len(self.col.batch.failed_objects) == 0, self.col.batch.failed_objects[:3]
    def search(self, Q, k, ef=None):
        self.col.config.update(vector_config=self.R.Vectors.update(name="default", vector_index_config=self.R.VectorIndex.hnsw(ef=ef if ef else -1)))
        return [[self.ids[int(o.properties["i"])] for o in self.col.query.near_vector(near_vector=q.tolist(), limit=k, return_properties=["i"]).objects] for q in Q]

class Milvus:                      # quickstart: MilvusClient.create_collection(dimension=d) → AUTOINDEX, COSINE. build → explicit HNSW. settle → wait until fully indexed.
    name = "milvus"
    def load(self, ids, X, build=None, settle=True):
        from pymilvus import MilvusClient, DataType
        self.c = MilvusClient(uri="http://127.0.0.1:19530"); self.ids = ids
        if self.c.has_collection("bench"): self.c.drop_collection("bench")
        if build:
            sch = MilvusClient.create_schema(auto_id=False); sch.add_field("id", DataType.INT64, is_primary=True); sch.add_field("vector", DataType.FLOAT_VECTOR, dim=X.shape[1])
            ip = self.c.prepare_index_params(); ip.add_index(field_name="vector", index_type="HNSW", metric_type="COSINE", params={"M": build["m"], "efConstruction": build["efc"]})
            self.c.create_collection("bench", schema=sch, index_params=ip)
        else:
            self.c.create_collection("bench", dimension=X.shape[1])
        for s in range(0, len(ids), 1000):
            self.c.insert("bench", [{"id": i, "vector": X[i].tolist()} for i in range(s, min(s + 1000, len(ids)))])
        self.c.flush("bench")
        idx = self.c.list_indexes("bench")[0]
        while settle:
            d = self.c.describe_index("bench", idx)
            if int(d.get("indexed_rows", 0)) >= len(ids) and int(d.get("pending_index_rows", 0)) == 0: break
            time.sleep(3)
        self.c.load_collection("bench")
        if settle:                 # the first load can still serve segments through the interim index; reload so the finished index is what answers
            time.sleep(5); self.c.release_collection("bench"); self.c.load_collection("bench"); time.sleep(5)
        self.index_info = self.c.describe_index("bench", idx); self.auto = build is None
    def search(self, Q, k, ef=None):
        # "level" is a Zilliz Cloud knob and had no effect here (recall flat for level 1-512, 2026-12-19). Open-source AUTOINDEX on CPU builds an HNSW-family
        # index (HNSW_SQ per the build defaults), which takes ef at search time, so the default build is swept with ef like every other engine.
        sp = {"params": {"ef": max(ef, k)}} if ef else None
        out = []
        for s in range(0, len(Q), 64):
            r = self.c.search("bench", data=Q[s:s + 64].tolist(), limit=k, output_fields=["id"], search_params=sp) if sp else self.c.search("bench", data=Q[s:s + 64].tolist(), limit=k, output_fields=["id"])
            out += [[self.ids[h["id"]] for h in row] for row in r]
        return out

ENGINES = {"exact": Exact, "qdrant": Qdrant, "pgvector": PgVector, "chroma": Chroma, "weaviate": Weaviate, "milvus": Milvus}
