#!/bin/bash
# Phase V: real engines with the guard. Usage: phaseV.sh pilot | phaseV.sh run <emb> "<engines>" <build_tag> <vm_gb>
# One engine at a time in a colima VM, pinned official images, every port bound to 127.0.0.1, containers and volumes removed after each run. Resumable.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python; mkdir -p $D/results/phaseV
L=/tmp/phaseV.pid; [ -f $L ] && kill -0 "$(cat $L)" 2>/dev/null && { echo already; exit 0; }; echo $$ > $L
up() { for i in $(seq 1 120); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 3; done; echo "NOT UP $1"; return 1; }
mem() { memory_pressure -Q | awk -F: '/free percentage/{gsub("[ %]","",$2);print $2}'; }
trim_() { sleep 15; colima ssh -- sudo sh -c 'sync; fstrim -a' >/dev/null 2>&1; }      # right after a delete the blocks are not free yet
clean() { docker rm -fv vq vp vc vw vm >/dev/null 2>&1; docker volume prune -af >/dev/null 2>&1; }
start() { case $1 in
  qdrant) docker run -d --name vq -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.16.2 >/dev/null; up http://127.0.0.1:6333/readyz;;
  weaviate) docker run -d --name vw -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e DEFAULT_VECTORIZER_MODULE=none -e PERSISTENCE_DATA_PATH=/var/lib/weaviate -e CLUSTER_HOSTNAME=node1 semitechnologies/weaviate:1.36.0 >/dev/null; up http://127.0.0.1:8080/v1/.well-known/ready; for i in $(seq 1 60); do nc -z 127.0.0.1 50051 && break; sleep 3; done;;
  chroma) docker run -d --name vc -p 127.0.0.1:8000:8000 chromadb/chroma:1.3.5 >/dev/null; up http://127.0.0.1:8000/api/v2/heartbeat;;
  milvus) docker run -d --name vm -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 -e DEPLOY_MODE=STANDALONE -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml -e COMMON_STORAGETYPE=local -v $D/code/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml milvusdb/milvus:v2.6.6 milvus run standalone >/dev/null; up http://127.0.0.1:9091/healthz; sleep 5;;
  pgvector) docker run -d --name vp -p 127.0.0.1:5432:5432 --shm-size=${SHM:-1g} -e POSTGRES_PASSWORD=bench pgvector/pgvector:pg17 -c maintenance_work_mem=${MWM:-512MB} >/dev/null; for i in $(seq 1 60); do docker exec vp pg_isready -U postgres >/dev/null 2>&1 && break; sleep 3; done; sleep 5;; esac; }
vm() { cur=$(colima list -j 2>/dev/null | sed -E 's/.*"memory":([0-9]+).*/\1/'); if ! colima status >/dev/null 2>&1 || [ "$((cur/1073741824))" != "$1" ]; then colima stop >/dev/null 2>&1; colima start --cpu 6 --memory $1 >/dev/null 2>&1; fi; echo "vm $(colima list | tail -1)"; }
if [ "$1" = pilot ]; then vm 6; for E in qdrant pgvector chroma weaviate milvus; do clean; start $E; $PY run_guard.py bge-small $E pilot 20000 2>&1 | tail -22; clean; done; trim_; colima stop >/dev/null 2>&1; echo "PILOT_DONE $(date)"; exit 0; fi
if [ "$1" = extra ]; then vm 9; export SHM=6g MWM=4GB
  [ "$2" = shuffled ] && { vm 14; export SHM=9g MWM=7GB; }      # random order needs the whole graph in memory while it is built
  for v in $([ "$2" = shuffled ] && echo shuffled || echo rand300k pages300k); do [ -s $D/results/phaseV/x_pgvector__$v.npz ] && continue; clean; start pgvector; echo "== $(date) pgvector $v"; caffeinate -i $PY run_pg_extra.py $v 2>&1 | grep --line-buffered -v Warning; done
  if [ "$2" != shuffled ] && [ ! -s $D/results/phaseV/lat_bge-small__qdrant__v1.json ]; then clean; start qdrant; echo "== $(date) qdrant timing"; $PY load_only.py qdrant; echo "qdrant: load (timing pass)"; caffeinate -i $PY lat_repeat.py bge-small qdrant v1 2>&1 | grep --line-buffered -v Warning; echo "GUARD_RUN_DONE timing"; fi
  clean; trim_; colima stop >/dev/null 2>&1; echo "PHASEV_EXTRA_DONE $(date)"; exit 0; fi
if [ "$1" = equal ]; then ENG=$2; TAG=$3; GB=$4; while [ "$(mem)" -lt 30 ]; do echo "$(date +%T) wait mem=$(mem)"; sleep 60; done; vm $GB; export SHM=${SHM:-7g} MWM=${MWM:-6GB}      # guard against more effort for all at the same cost (equal_cost.py)
  for E in $ENG; do [ -s $D/results/phaseV/bge-small__${E}__${TAG}.npz ] && { echo "have $E"; continue; }; case $E in pgvector) x=${X0:-105};; milvus) x=75;; qdrant) x=160;; weaviate) x=170;; chroma) x=230;; esac
    clean; start $E; echo "== $(date) equal cost $E $TAG"; caffeinate -i $PY equal_cost.py $E $TAG $x 2>&1 | grep --line-buffered -v -i warn; echo "GUARD_RUN_DONE timing"; clean; [ "$(mem)" -gt 25 ] && trim_; echo "disk $(df -g /System/Volumes/Data | awk 'NR==2{print $4}') GB"; done
  clean; colima stop >/dev/null 2>&1; echo "PHASEV_EQUAL_DONE $ENG $TAG $(date)"; exit 0; fi
if [ "$1" = equal2 ]; then EMB=$2; ENG=$3; TAG=$4; GB=$5; while [ "$(mem)" -lt 30 ]; do echo "$(date +%T) wait mem=$(mem)"; sleep 60; done; vm $GB; export SHM=${SHM:-7g} MWM=${MWM:-6GB}      # guard, uniform effort and mix at the same cost, any embedding model, all question sets (equal_cost2.py)
  for E in $ENG; do [ -s $D/results/phaseV/${EMB}__${E}__${TAG}.npz ] && { echo "have $E"; continue; }; case $E in pgvector) x=110;; milvus) x=75;; qdrant) x=160;; weaviate) x=300;; chroma) x=160;; esac
    clean; start $E; echo "== $(date) equal cost 2 $EMB $E $TAG"; EMB=$EMB caffeinate -i $PY equal_cost2.py $E $TAG $x 2>&1 | grep --line-buffered -v -i "warn\|fork parent"; rm -f /tmp/timing_now; echo "GUARD_RUN_DONE timing"; docker ps -a --format '{{.Names}} {{.Status}}'; clean; [ "$(mem)" -gt 25 ] && trim_; echo "disk $(df -g /System/Volumes/Data | awk 'NR==2{print $4}') GB"; done
  clean; colima stop >/dev/null 2>&1; echo "PHASEV_EQUAL2_DONE $EMB $ENG $TAG $(date)"; exit 0; fi
if [ "$1" = shuffled4 ]; then      # random loading order in the other four products (load_only_shuffled.py); a pilot with 20,000 passages first
  ENG=${2:-qdrant chroma milvus weaviate}; for E in $ENG; do [ -s $D/results/phaseV/x_${E}__shuffled.npz ] && { echo "have $E"; continue; }
    [ $E = weaviate ] && vm 14 || vm 11      # Weaviate ran out of memory at 10 GB with random order
    clean; start $E; $PY load_only_shuffled.py $E 20000 2>&1 | grep -v -i warn; rm -f $D/results/phaseV/x_${E}__shuffled_pilot.npz; clean; start $E; echo "== $(date) $E shuffled"; caffeinate -i $PY load_only_shuffled.py $E 2>&1 | grep --line-buffered -v -i "warn\|_target"; clean; [ "$(mem)" -gt 25 ] && trim_; echo "disk $(df -g /System/Volumes/Data | awk 'NR==2{print $4}') GB"; done
  clean; colima stop >/dev/null 2>&1; echo "PHASEV_SHUFFLED4_DONE $(date)"; exit 0; fi
if [ "$1" = marco300k ]; then vm 9; export SHM=6g MWM=4GB      # samples of the second collection in pgvector
  for s in 0 1; do [ -s $D/results/phaseV/x_pgvector__marco300k_s$s.npz ] && continue; clean; start pgvector; echo "== $(date) pgvector marco300k $s"; caffeinate -i $PY run_pg_marco300k.py $s 2>&1 | grep --line-buffered -v Warning; done
  clean; trim_; colima stop >/dev/null 2>&1; echo "PHASEV_MARCO300K_DONE $(date)"; exit 0; fi
if [ "$1" = rates ]; then EMB=$2; ENG=$3; GB=$4; while [ "$(mem)" -lt 30 ]; do echo "$(date +%T) wait mem=$(mem)"; sleep 60; done; vm $GB; export SHM=${SHM:-7g} MWM=${MWM:-6GB}      # rates of guard and uniform effort with the questions of every set (equal_rates.py)
  for E in $ENG; do [ -s $D/results/phaseV/${RP}rates_${EMB}__${E}.json ] && { echo "have rates $EMB $E"; continue; }
    clean; start $E; echo "== $(date) rates $EMB $E"; caffeinate -i $PY equal_rates.py $EMB $E 2>&1 | grep --line-buffered -v -i "warn\|fork parent\|_target\|client.close"; rm -f /tmp/timing_now; echo "GUARD_RUN_DONE timing"; clean; [ "$(mem)" -gt 25 ] && trim_; echo "disk $(df -g /System/Volumes/Data | awk 'NR==2{print $4}') GB"; done
  clean; colima stop >/dev/null 2>&1; echo "PHASEV_RATES_DONE $EMB $ENG $(date)"; exit 0; fi
EMB=$2; ENG=$3; TAG=$4; GB=$5; while [ "$(mem)" -lt 30 ]; do echo "$(date +%T) wait mem=$(mem)"; sleep 60; done
vm $GB; [ $GB -ge 9 ] && { export SHM=6g MWM=4GB; } || { export SHM=4g MWM=3GB; }; [ $GB -ge 10 ] && export SHM=7g MWM=6GB      # memory for building the pgvector index only; with 6 GB the whole graph fits, so the build does not fall back to disk
for E in $ENG; do [ -s $D/results/phaseV/${EMB}__${E}__${TAG}.npz ] && { echo "have $E"; continue; }
  clean; start $E; echo "== $(date) $EMB $E $TAG"; caffeinate -i $PY run_guard.py $EMB $E $TAG 2>&1 | grep --line-buffered -v Warning
  [ $EMB = bge-small ] && [ $TAG != v5 ] && [ $TAG != v6 ] && { echo "$E: load (timing pass)"; caffeinate -i $PY lat_repeat.py $EMB $E $TAG 2>&1 | grep --line-buffered -v Warning; echo "GUARD_RUN_DONE timing"; }
  [ $EMB = bge-small ] && { [ $TAG = v5 ] || [ $TAG = v6 ]; } && { echo "$E: load (cost of a repeat)"; TAG=$TAG $PY repeat_equal_cost.py $E 2>&1 | grep --line-buffered -v -i warn; echo "GUARD_RUN_DONE timing"; }
  docker ps -a --format '{{.Names}} {{.Status}}'; clean; [ "$(mem)" -gt 25 ] && trim_; echo "disk $(df -g /System/Volumes/Data | awk 'NR==2{print $4}') GB"; done
clean; colima stop >/dev/null 2>&1; echo "PHASEV_DONE $EMB $ENG $TAG $(date)"
