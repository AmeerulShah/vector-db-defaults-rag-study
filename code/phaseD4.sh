#!/bin/bash
# Phase D4: Milvus default (AUTOINDEX) build swept with search ef (the earlier sweep passed "level", which open-source Milvus ignores).
# 7 BEIR sets + NQ (ef 128/512). Also records which index AUTOINDEX actually builds (from the server log) as evidence.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python
[ "$(pgrep -f "^/bin/bash ./phaseD4.sh$" | grep -vw $$ | wc -l | tr -d " ")" -gt 1 ] && { echo already; exit 0; }
while pgrep -f "^/bin/bash ./phaseD[23].sh$" >/dev/null; do sleep 60; done
pgrep -f stats_sampler.sh >/dev/null || (nohup ./stats_sampler.sh >> ../logs/docker_stats_2026-12-19.csv 2>/dev/null < /dev/null &)
up() { for i in $(seq 1 120); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 5; done; echo "NOT UP $1"; }
guard() { while :; do fd=$(df -g / | awk 'NR==2{print $4}'); mf=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  if [ "$fd" -lt 25 ] || [ "$mf" -lt 15 ]; then echo "GUARD wait disk=${fd}G mem=${mf}% $(date)"; sleep 120; else return; fi; done; }
docker rm -f vq vp vc vw vm >/dev/null 2>&1
docker run -d --name vm -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 -e DEPLOY_MODE=STANDALONE -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml -e COMMON_STORAGETYPE=local -v $D/code/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml milvusdb/milvus:v2.6.6 milvus run standalone; up http://127.0.0.1:9091/healthz
for S in scifact nfcorpus trec-covid fiqa__bge-base-en-v1.5 scifact__bge-base-en-v1.5 nfcorpus__bge-base-en-v1.5 trec-covid__bge-base-en-v1.5; do
  [ -s $D/results/$S/milvus__dflt-ef512__k10.json ] || { guard; caffeinate -i $PY run_sweep.py $S milvus dflt default def,40,64,128,256,512 10; }
  [ "$S" = scifact ] && docker logs vm 2>&1 | grep -i -o '.\{0,80\}\(HNSW_SQ\|sq_type\|refine_type\|efConstruction\).\{0,120\}' | head -5 > ../logs/milvus_autoindex_evidence.txt
  echo "DONE $S milvus-ef $(date)"
done
mkdir -p $D/results/nq/_superseded_level; mv -n $D/results/nq/milvus__dflt-ef128__k10.json $D/results/nq/milvus__dflt-ef512__k10.json $D/results/nq/_superseded_level/ 2>/dev/null
[ -s $D/results/nq/milvus__dflt-ef512__k10.json ] || { guard; caffeinate -i $PY run_sweep.py nq milvus dflt default 128,512 10; }
docker rm -f vm >/dev/null 2>&1
$PY phase_c.py > ../logs/phaseC_rerun.log 2>&1
echo "PHASED4_DONE $(date)"
