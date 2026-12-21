#!/bin/bash
# Phase N (reviewer-proofing after the editor screen):
#  1) NQ search-effort sweep ef 40/64/256 on each default build (so held-out calibration can be done on NQ itself), Chroma ef=512 with an 18 GB VM;
#  2) RAG answers for the new NQ runs (4 generators, prompt-hash cache);
#  3) rebuild variation vs VM core count: FiQA, 3 fresh default builds of Qdrant and Milvus with a 2-vCPU VM (compare with 6 vCPU and 1 core).
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python; R=$D/results/nq
[ "$(pgrep -f "^/bin/bash ./phaseN.sh$" | grep -vw $$ | wc -l | tr -d " ")" -gt 1 ] && { echo already; exit 0; }
up() { for i in $(seq 1 120); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 5; done; echo "NOT UP $1"; }
guard() { while :; do fd=$(df -g / | awk 'NR==2{print $4}'); mf=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  if [ "$fd" -lt 25 ] || [ "$mf" -lt 10 ]; then echo "GUARD wait disk=${fd}G mem=${mf}% $(date)"; sleep 120; else return; fi; done; }
colima stop >/dev/null 2>&1; colima start --cpu 6 --memory 18 >/dev/null 2>&1
(nohup ./stats_sampler.sh >> ../logs/docker_stats_2026-12-19.csv 2>/dev/null < /dev/null &)
for E in qdrant weaviate milvus pgvector chroma; do
  docker rm -fv vq vp vc vw vm >/dev/null 2>&1; docker volume prune -af >/dev/null 2>&1
  case $E in
    qdrant) docker run -d --name vq -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.16.2; up http://127.0.0.1:6333/readyz;;
    weaviate) docker run -d --name vw -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e DEFAULT_VECTORIZER_MODULE=none -e PERSISTENCE_DATA_PATH=/var/lib/weaviate -e CLUSTER_HOSTNAME=node1 semitechnologies/weaviate:1.36.0; up http://127.0.0.1:8080/v1/.well-known/ready; for i in $(seq 1 60); do nc -z 127.0.0.1 50051 && break; sleep 3; done;;
    chroma) docker run -d --name vc -p 127.0.0.1:8000:8000 chromadb/chroma:1.3.5; up http://127.0.0.1:8000/api/v2/heartbeat;;
    milvus) docker run -d --name vm -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 -e DEPLOY_MODE=STANDALONE -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml -e COMMON_STORAGETYPE=local -v $D/code/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml milvusdb/milvus:v2.6.6 milvus run standalone; up http://127.0.0.1:9091/healthz;;
    pgvector) docker run -d --name vp -p 127.0.0.1:5432:5432 --shm-size=6g -e POSTGRES_PASSWORD=bench pgvector/pgvector:pg17 -c maintenance_work_mem=4GB; for i in $(seq 1 60); do docker exec vp pg_isready -U postgres >/dev/null 2>&1 && break; sleep 3; done; sleep 5;;
  esac
  if [ $E = chroma ]; then [ -s $R/chroma__dflt-ef512__k10.json ] || { guard; caffeinate -i $PY run_sweep.py nq chroma dflt default 512 10; }
  else [ -s $R/${E}__dflt-ef256__k10.json ] || { guard; caffeinate -i $PY run_sweep.py nq $E dflt default 40,64,256 10; }; fi
  echo "DONE nq-sweep $E $(date)"
done
docker rm -fv vq vp vc vw vm >/dev/null 2>&1; docker volume prune -af >/dev/null 2>&1; colima ssh -- sudo fstrim -a >/dev/null 2>&1; colima stop >/dev/null 2>&1
# 2) answers for the new runs
LB=$LLAMA_BIN; M=$MODELS
FILES="$R/exact__default__k10.json"; for f in $R/*__dflt-ef40__k10.json $R/*__dflt-ef64__k10.json $R/*__dflt-ef256__k10.json $R/chroma__dflt-ef512__k10.json; do [ -s $f ] && FILES="$FILES $f"; done
for spec in "qwen25-3b:Qwen2.5-3B-Instruct-gguf/Qwen2.5-3B-Instruct-q4_k_m.gguf" "qwen25-7b:Qwen2.5-7B-Instruct-gguf/Qwen2.5-7B-Instruct-q4_k_m.gguf" "llama32-3b:Llama-3.2-3B-Instruct-gguf/Llama-3.2-3B-Instruct-q4_k_m.gguf" "phi4-mini:Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-q4_k_m.gguf"; do
  tag=${spec%%:*}; gg=$M/${spec#*:}; [ -f $R/answers_$tag/DONE_N ] && continue
  $LB/llama-server -m $gg --port 8091 -c 8192 -ngl 99 --jinja -np 1 --no-webui > ../logs/llama_server_${tag}_N.log 2>&1 &
  SP=$!; for i in $(seq 1 60); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; sleep 5; done
  echo "== $(date) $tag"; caffeinate -i $PY rag_answer.py nq $tag http://127.0.0.1:8091 $FILES && touch $R/answers_$tag/DONE_N
  kill $SP; sleep 5
done
$PY phase_g.py > ../logs/phaseG_rerunN.log 2>&1
# 3) rebuild variation with 2 vCPUs
colima start --cpu 2 --memory 8 >/dev/null 2>&1
for E in qdrant milvus; do
  docker rm -fv vq vm >/dev/null 2>&1
  [ $E = qdrant ] && { docker run -d --name vq -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.16.2; up http://127.0.0.1:6333/readyz; }
  [ $E = milvus ] && { docker run -d --name vm -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 -e DEPLOY_MODE=STANDALONE -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml -e COMMON_STORAGETYPE=local -v $D/code/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml milvusdb/milvus:v2.6.6 milvus run standalone; up http://127.0.0.1:9091/healthz; }
  for r in 1 2 3; do [ -s $D/results/fiqa/${E}__vcpu2rep${r}__k10.json ] || caffeinate -i $PY run_pilot.py fiqa $E 10 vcpu2rep$r; done
done
docker rm -fv vq vm >/dev/null 2>&1; docker volume prune -af >/dev/null 2>&1; colima stop >/dev/null 2>&1; colima start --cpu 6 --memory 14 >/dev/null 2>&1; colima stop >/dev/null 2>&1
echo "PHASEN_DONE $(date)"
