#!/bin/bash
# Phase B (all BEIR sets, both embedding models): per engine, one container at a time:
# defaults + ef sweep, matched build (M=16, efC=128) ef sweep, 3 fresh default rebuilds, k=100 at defaults. Resumable: skips finished files.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python
[ "$(pgrep -f "^/bin/bash ./phaseB_all.sh$" | grep -vw $$ | wc -l | tr -d " ")" -gt 1 ] && { echo already; exit 0; }
SETS="scifact nfcorpus trec-covid fiqa__bge-base-en-v1.5 scifact__bge-base-en-v1.5 nfcorpus__bge-base-en-v1.5 trec-covid__bge-base-en-v1.5"
guard() { while :; do
  fd=$(df -g / | awk 'NR==2{print $4}'); mf=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  bt=$(pmset -g batt | grep -o '[0-9]*%' | tr -d %); ac=$(pmset -g batt | grep -c "AC Power")
  if [ "$fd" -lt 25 ] || [ "$mf" -lt 15 ] || { [ "$bt" -lt 20 ] && [ "$ac" -eq 0 ]; } || [ "$bt" -lt 12 ]; then echo "GUARD wait disk=${fd}G mem=${mf}% batt=${bt}% $(date)"; sleep 120; else return; fi; done; }
up() { for i in $(seq 1 90); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 5; done; echo "NOT UP $1"; }
have() { [ -s "$D/results/$1/$2" ]; }
colima status >/dev/null 2>&1 || colima start --cpu 6 --memory 10
docker rm -f vq vp vc vw vm >/dev/null 2>&1
for S in $SETS fiqa; do for K in 10 100; do have $S exact__default__k$K.json || { guard; caffeinate -i $PY run_pilot.py $S exact $K default; }; done; done
for E in qdrant pgvector chroma weaviate milvus; do
  echo "== $(date) $E"
  case $E in
    qdrant) docker run -d --name vq -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.16.2; up http://127.0.0.1:6333/readyz;;
    weaviate) docker run -d --name vw -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e DEFAULT_VECTORIZER_MODULE=none -e PERSISTENCE_DATA_PATH=/var/lib/weaviate -e CLUSTER_HOSTNAME=node1 semitechnologies/weaviate:1.36.0; up http://127.0.0.1:8080/v1/.well-known/ready;;
    chroma) docker run -d --name vc -p 127.0.0.1:8000:8000 chromadb/chroma:1.3.5; up http://127.0.0.1:8000/api/v2/heartbeat;;
    milvus) docker run -d --name vm -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 -e DEPLOY_MODE=STANDALONE -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml -e COMMON_STORAGETYPE=local -v $D/code/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml milvusdb/milvus:v2.6.6 milvus run standalone; up http://127.0.0.1:9091/healthz;;
    pgvector) docker run -d --name vp -p 127.0.0.1:5432:5432 -e POSTGRES_PASSWORD=bench pgvector/pgvector:pg17; sleep 20;;
  esac
  for S in $SETS; do
    have $S ${E}__dflt-ef512__k10.json || { guard; caffeinate -i $PY run_sweep.py $S $E dflt default def,40,64,128,256,512 10; }
    have $S ${E}__matched-ef512__k10.json || { guard; caffeinate -i $PY run_sweep.py $S $E matched 16,128 16,32,64,128,256,512 10; }
    for r in rep1 rep2 rep3; do have $S ${E}__${r}__k10.json || { guard; caffeinate -i $PY run_pilot.py $S $E 10 $r; }; done
    have $S ${E}__default__k100.json || { guard; caffeinate -i $PY run_pilot.py $S $E 100 default; }
    echo "DONE $S $E $(date)"
  done
  have fiqa ${E}__rep3__k10.json || { guard; caffeinate -i $PY run_pilot.py fiqa $E 10 rep3; }
  have fiqa ${E}__default__k100.json || { guard; caffeinate -i $PY run_pilot.py fiqa $E 100 default; }
  docker rm -f vq vp vc vw vm >/dev/null 2>&1
done
echo "PHASEB_ALL_DONE $(date)"
