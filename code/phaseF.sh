#!/bin/bash
# Phase F: RAG answers on NQ (2,255 questions with gold answers) from each retrieval run vs exact-search contexts.
# 3 model families (Qwen, Meta, Microsoft), Q4_K_M GGUF, llama-server b12801, greedy, own chat template, prompt cache off.
# Identical prompts are generated once (hash cache), so answer differences come from retrieval alone.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python
[ "$(pgrep -f "^/bin/bash ./phaseF.sh$" | grep -vw $$ | wc -l | tr -d " ")" -gt 1 ] && { echo already; exit 0; }
LB=$LLAMA_BIN
M=$MODELS
guard() { while :; do fd=$(df -g / | awk 'NR==2{print $4}'); mf=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  bt=$(pmset -g batt | grep -o '[0-9]*%' | tr -d %); ac=$(pmset -g batt | grep -c "AC Power")
  if [ "$fd" -lt 25 ] || [ "$mf" -lt 15 ] || { [ "$bt" -lt 20 ] && [ "$ac" -eq 0 ]; }; then echo "GUARD wait disk=${fd}G mem=${mf}% batt=${bt}% $(date)"; sleep 120; else return; fi; done; }
# engines are not needed: free their disk and memory
docker rm -fv vq vp vc vw vm >/dev/null 2>&1; docker volume prune -af >/dev/null 2>&1; colima ssh -- sudo fstrim -a >/dev/null 2>&1; colima stop >/dev/null 2>&1
R=$D/results/nq
FILES="$R/exact__default__k10.json"
for E in qdrant weaviate milvus pgvector chroma; do for t in dflt-efdef dfltrep1-efdef dfltrep2-efdef dflt-ef128; do [ -s $R/${E}__${t}__k10.json ] && FILES="$FILES $R/${E}__${t}__k10.json"; done; done
for spec in "qwen25-3b:Qwen2.5-3B-Instruct-gguf/Qwen2.5-3B-Instruct-q4_k_m.gguf" "llama32-3b:Llama-3.2-3B-Instruct-gguf/Llama-3.2-3B-Instruct-q4_k_m.gguf" "phi4-mini:Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-q4_k_m.gguf"; do
  tag=${spec%%:*}; gg=$M/${spec#*:}
  [ -f $R/answers_$tag/DONE ] && continue
  guard
  $LB/llama-server -m $gg --port 8091 -c 8192 -ngl 99 --jinja -np 1 --no-webui > ../logs/llama_server_$tag.log 2>&1 &
  SP=$!; for i in $(seq 1 60); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; sleep 5; done
  echo "== $(date) $tag"
  caffeinate -i $PY rag_answer.py nq $tag http://127.0.0.1:8091 $FILES && touch $R/answers_$tag/DONE
  kill $SP; sleep 5
done
echo "PHASEF_DONE $(date)"
