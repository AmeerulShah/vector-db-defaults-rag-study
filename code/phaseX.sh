#!/bin/bash
# Phase X: client environment (R4 / IS "verified environments"). Same index, queried from macOS (host Python) and from Ubuntu 24.04 (container Python);
# exact search recomputed in both. Expect identical lists: retrieval results depend on the engine and index, not on the client platform.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python; S=fiqa
up() { for i in $(seq 1 120); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 5; done; echo "NOT UP $1"; }
colima status >/dev/null 2>&1 || colima start --cpu 6 --memory 14
pgrep -f stats_sampler.sh >/dev/null || (nohup ./stats_sampler.sh >> ../logs/docker_stats_2026-12-19.csv 2>/dev/null < /dev/null &)
docker rm -fv vq vp >/dev/null 2>&1
docker run -d --name vq -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.16.2; up http://127.0.0.1:6333/readyz
docker run -d --name vp -p 127.0.0.1:5432:5432 -e POSTGRES_PASSWORD=bench pgvector/pgvector:pg17
for i in $(seq 1 60); do docker exec vp pg_isready -U postgres >/dev/null 2>&1 && break; sleep 3; done; sleep 5
for E in qdrant pgvector; do $PY xclient.py build $E $S; $PY xclient.py query $E $S macos; done
$PY xclient.py exact exact $S macos
# Ubuntu client: same data and code mounted read-only, results written back
docker run --rm --network host -v $D/code:/vdb/code:ro -v $D/data/$S:/vdb/data/$S:ro -v $D/results:/vdb/results -e VDB=/vdb ubuntu:24.04 bash -c \
 "apt-get update -qq >/dev/null && apt-get install -y -qq python3-venv >/dev/null && python3 -m venv /v && /v/bin/pip -q install numpy faiss-cpu qdrant-client 'psycopg[binary]' pgvector >/dev/null && /v/bin/python -c 'import platform;print(platform.platform())' && for E in qdrant pgvector; do /v/bin/python /vdb/code/xclient.py query \$E $S ubuntu; done && /v/bin/python /vdb/code/xclient.py exact exact $S ubuntu"
docker rm -fv vq vp >/dev/null 2>&1; docker volume prune -af >/dev/null 2>&1
$PY - <<'PY'
import json
R='$VDB/results/xclient/'; out={}
for e in ['qdrant','pgvector','exact']:
    a=json.load(open(f'{R}fiqa__{e}__macos.json'))['results']; b=json.load(open(f'{R}fiqa__{e}__ubuntu.json'))['results']
    out[e]={'queries':len(a),'identical_lists':sum(a[q]==b[q] for q in a)/len(a)}
json.dump(out,open(R+'summary.json','w'),indent=1); print(out)
PY
colima stop >/dev/null 2>&1
echo "PHASEX_DONE $(date)"
