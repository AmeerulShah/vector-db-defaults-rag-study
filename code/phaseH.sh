#!/bin/bash
# Phase H: cause of rebuild-to-rebuild differences. Same data, same engine image, 3 fresh default builds with the container pinned to ONE CPU core
# (--cpuset-cpus 0) vs the 3 earlier builds on 6 cores. If single-core builds return identical lists, parallel graph insertion is the cause.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python
[ "$(pgrep -f "^/bin/bash ./phaseH.sh$" | grep -vw $$ | wc -l | tr -d " ")" -gt 1 ] && { echo already; exit 0; }
up() { for i in $(seq 1 120); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 5; done; echo "NOT UP $1"; }
colima status >/dev/null 2>&1 || colima start --cpu 6 --memory 14
pgrep -f stats_sampler.sh >/dev/null || (nohup ./stats_sampler.sh >> ../logs/docker_stats_2026-12-19.csv 2>/dev/null < /dev/null &)
S=fiqa; C="--cpuset-cpus 0"
for E in qdrant weaviate chroma pgvector milvus; do
  docker rm -fv vq vp vc vw vm >/dev/null 2>&1
  case $E in
    qdrant) docker run -d $C --name vq -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.16.2; up http://127.0.0.1:6333/readyz;;
    weaviate) docker run -d $C --name vw -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e DEFAULT_VECTORIZER_MODULE=none -e PERSISTENCE_DATA_PATH=/var/lib/weaviate -e CLUSTER_HOSTNAME=node1 semitechnologies/weaviate:1.36.0; up http://127.0.0.1:8080/v1/.well-known/ready;;
    chroma) docker run -d $C --name vc -p 127.0.0.1:8000:8000 chromadb/chroma:1.3.5; up http://127.0.0.1:8000/api/v2/heartbeat;;
    milvus) docker run -d $C --name vm -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 -e DEPLOY_MODE=STANDALONE -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml -e COMMON_STORAGETYPE=local -v $D/code/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml milvusdb/milvus:v2.6.6 milvus run standalone; up http://127.0.0.1:9091/healthz;;
    pgvector) docker run -d $C --name vp -p 127.0.0.1:5432:5432 -e POSTGRES_PASSWORD=bench pgvector:pg17; sleep 20;;
  esac
  for r in 1 2 3; do [ -s $D/results/$S/${E}__core1rep${r}__k10.json ] || caffeinate -i $PY run_pilot.py $S $E 10 core1rep$r; done
  docker rm -fv vq vp vc vw vm >/dev/null 2>&1; echo "DONE $E $(date)"
done
docker volume prune -af >/dev/null 2>&1; colima ssh -- sudo fstrim -a >/dev/null 2>&1
$PY - <<'PY'
import json,itertools
R='$VDB/results/fiqa/'
out={}
for e in ['qdrant','weaviate','chroma','pgvector','milvus']:
    for tag in ['rep','core1rep']:
        try: runs=[json.load(open(f'{R}{e}__{tag}{i}__k10.json'))['results'] for i in (1,2,3)]
        except Exception as ex: continue
        pairs=list(itertools.combinations(runs,2)); qs=list(runs[0])
        out[f'{e}__{tag}']=sum(sum(a[q]==b[q] for q in qs)/len(qs) for a,b in pairs)/len(pairs)
json.dump(out,open(R+'../phaseH_identical_lists.json','w'),indent=1); print(out)
PY
echo "PHASEH_DONE $(date)"
