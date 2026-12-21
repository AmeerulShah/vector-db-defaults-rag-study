#!/bin/bash
# Phase D2: third NQ build per engine (3 builds total, matching the BEIR sets). Was: Phase D: NQ scale point (2.68M passages). Waits for phase B, refills any phase B gaps (resumable), then one engine container at a time:
# default build -> ef def/128/512, one fresh default rebuild. pgvector: maintenance_work_mem=4GB as its README recommends for large HNSW builds.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python
[ "$(pgrep -f "^/bin/bash ./phaseD2.sh$" | grep -vw $$ | wc -l | tr -d " ")" -gt 1 ] && { echo already; exit 0; }
while pgrep -f "^/bin/bash ./phaseD.sh$" >/dev/null; do sleep 60; done
pgrep -f stats_sampler.sh >/dev/null || (nohup ./stats_sampler.sh >> ../logs/docker_stats_2026-12-19.csv 2>/dev/null < /dev/null &)
guard() { while :; do
  fd=$(df -g / | awk 'NR==2{print $4}'); mf=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  bt=$(pmset -g batt | grep -o '[0-9]*%' | tr -d %); ac=$(pmset -g batt | grep -c "AC Power")
  if [ "$fd" -lt 25 ] || [ "$mf" -lt 15 ] || { [ "$bt" -lt 20 ] && [ "$ac" -eq 0 ]; } || [ "$bt" -lt 12 ]; then echo "GUARD wait disk=${fd}G mem=${mf}% batt=${bt}% $(date)"; sleep 120; else return; fi; done; }
up() { for i in $(seq 1 120); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 5; done; echo "NOT UP $1"; }
have() { [ -s "$D/results/nq/$1" ]; }
colima status >/dev/null 2>&1 || colima start --cpu 6 --memory 10
docker rm -f vq vp vc vw vm >/dev/null 2>&1
have exact__default__k10.json || caffeinate -i $PY run_pilot.py nq exact 10 default
for E in qdrant weaviate milvus pgvector chroma; do
  have ${E}__dfltrep2-efdef__k10.json && continue
  echo "== $(date) $E"
  case $E in
    qdrant) docker run -d --name vq -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.16.2; up http://127.0.0.1:6333/readyz;;
    weaviate) docker run -d --name vw -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e DEFAULT_VECTORIZER_MODULE=none -e PERSISTENCE_DATA_PATH=/var/lib/weaviate -e CLUSTER_HOSTNAME=node1 semitechnologies/weaviate:1.36.0; up http://127.0.0.1:8080/v1/.well-known/ready;;
    chroma) docker run -d --name vc -p 127.0.0.1:8000:8000 chromadb/chroma:1.3.5; up http://127.0.0.1:8000/api/v2/heartbeat;;
    milvus) docker run -d --name vm -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 -e DEPLOY_MODE=STANDALONE -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml -e COMMON_STORAGETYPE=local -v $D/code/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml milvusdb/milvus:v2.6.6 milvus run standalone; up http://127.0.0.1:9091/healthz;;
    pgvector) docker run -d --name vp -p 127.0.0.1:5432:5432 --shm-size=6g -e POSTGRES_PASSWORD=bench pgvector/pgvector:pg17 -c maintenance_work_mem=4GB; sleep 20;;
  esac
  have ${E}__dfltrep2-efdef__k10.json || { guard; caffeinate -i $PY run_sweep.py nq $E dfltrep2 default def 10; }
  docker rm -f vq vp vc vw vm >/dev/null 2>&1
  echo "DONE nq $E $(date)"
done
echo "PHASED2_DONE $(date)"
