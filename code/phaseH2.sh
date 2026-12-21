#!/bin/bash
# Phase H re-run for Weaviate and pgvector: single-core containers start slower (gRPC / Postgres not ready after the HTTP check), so wait for the real ports.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python; S=fiqa; C="--cpuset-cpus 0"
colima status >/dev/null 2>&1 || colima start --cpu 6 --memory 14
docker rm -fv vw vp >/dev/null 2>&1
docker run -d $C --name vw -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e DEFAULT_VECTORIZER_MODULE=none -e PERSISTENCE_DATA_PATH=/var/lib/weaviate -e CLUSTER_HOSTNAME=node1 semitechnologies/weaviate:1.36.0
for i in $(seq 1 120); do nc -z 127.0.0.1 50051 && curl -sf http://127.0.0.1:8080/v1/.well-known/ready >/dev/null && break; sleep 5; done; sleep 15
for r in 1 2 3; do [ -s $D/results/$S/weaviate__core1rep${r}__k10.json ] || caffeinate -i $PY run_pilot.py $S weaviate 10 core1rep$r; done
docker rm -fv vw >/dev/null 2>&1
docker run -d $C --name vp -p 127.0.0.1:5432:5432 -e POSTGRES_PASSWORD=bench pgvector/pgvector:pg17
for i in $(seq 1 120); do docker exec vp pg_isready -U postgres >/dev/null 2>&1 && break; sleep 5; done; sleep 10
for r in 1 2 3; do [ -s $D/results/$S/pgvector__core1rep${r}__k10.json ] || caffeinate -i $PY run_pilot.py $S pgvector 10 core1rep$r; done
docker rm -fv vp >/dev/null 2>&1; docker volume prune -af >/dev/null 2>&1
$PY - <<'PY'
import json,itertools
R='$VDB/results/fiqa/'
out={}
for e in ['qdrant','weaviate','chroma','pgvector','milvus']:
    for tag in ['rep','core1rep']:
        try: runs=[json.load(open(f'{R}{e}__{tag}{i}__k10.json'))['results'] for i in (1,2,3)]
        except Exception: continue
        qs=list(runs[0]); pairs=list(itertools.combinations(runs,2))
        out[f'{e}__{tag}']=sum(sum(a[q]==b[q] for q in qs)/len(qs) for a,b in pairs)/len(pairs)
json.dump(out,open(R+'../phaseH_identical_lists.json','w'),indent=1); print(out)
PY
colima stop >/dev/null 2>&1
echo "PHASEH2_DONE $(date)"
