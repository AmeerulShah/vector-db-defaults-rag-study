#!/bin/bash
# Phase D3 (follow-ups): (1) NQ Chroma second fresh build at defaults (its ef=512 pass ran out of memory at 13.3 of 13.6 GB: reported as a resource limit);
# (2) FiQA Milvus default sweep + rebuilds re-run with settle-after-indexing, matching the other sets (old unsettled files moved to _superseded).
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python
[ "$(pgrep -f "^/bin/bash ./phaseD3.sh$" | grep -vw $$ | wc -l | tr -d " ")" -gt 1 ] && { echo already; exit 0; }
while pgrep -f "^/bin/bash ./phaseD2.sh$" >/dev/null; do sleep 60; done
pgrep -f stats_sampler.sh >/dev/null || (nohup ./stats_sampler.sh >> ../logs/docker_stats_2026-12-19.csv 2>/dev/null < /dev/null &)
up() { for i in $(seq 1 120); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 5; done; echo "NOT UP $1"; }
guard() { while :; do fd=$(df -g / | awk 'NR==2{print $4}'); mf=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  if [ "$fd" -lt 25 ] || [ "$mf" -lt 15 ]; then echo "GUARD wait disk=${fd}G mem=${mf}% $(date)"; sleep 120; else return; fi; done; }
docker rm -f vq vp vc vw vm >/dev/null 2>&1
if [ ! -s $D/results/nq/chroma__dfltrep1-efdef__k10.json ]; then
  docker run -d --name vc -p 127.0.0.1:8000:8000 chromadb/chroma:1.3.5; up http://127.0.0.1:8000/api/v2/heartbeat
  guard; caffeinate -i $PY run_sweep.py nq chroma dfltrep1 default def 10; docker rm -f vc >/dev/null 2>&1; echo "DONE nq chroma rep1 $(date)"
fi
mkdir -p $D/results/fiqa/_superseded_unsettled
for f in $D/results/fiqa/milvus__dflt-ef*__k10.json $D/results/fiqa/milvus__default__k10.json $D/results/fiqa/milvus__rep1__k10.json $D/results/fiqa/milvus__rep2__k10.json; do
  [ -f "$f" ] && ! grep -q '"settled' /dev/null && [ "$(stat -f %Sm -t %Y%m%d "$f")" -lt 20261219 ] && mv -n "$f" $D/results/fiqa/_superseded_unsettled/; done
docker run -d --name vm -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 -e DEPLOY_MODE=STANDALONE -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml -e COMMON_STORAGETYPE=local -v $D/code/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml milvusdb/milvus:v2.6.6 milvus run standalone; up http://127.0.0.1:9091/healthz
[ -s $D/results/fiqa/milvus__dflt-ef512__k10.json ] || { guard; caffeinate -i $PY run_sweep.py fiqa milvus dflt default def,40,64,128,256,512 10; }
for r in rep1 rep2; do [ -s $D/results/fiqa/milvus__${r}__k10.json ] || { guard; caffeinate -i $PY run_pilot.py fiqa milvus 10 $r; }; done
[ -s $D/results/fiqa/milvus__default__k10.json ] || { guard; caffeinate -i $PY run_pilot.py fiqa milvus 10 default; }
docker rm -f vm >/dev/null 2>&1
echo "PHASED3_DONE $(date)"
