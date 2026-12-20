#!/bin/bash
# Phase F2: RAG answers for the higher-effort NQ runs (ef=512), to test whether calibration closes the answer gap that ef=128 left for pgvector.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python
LB=$LLAMA_BIN
M=$MODELS; R=$D/results/nq
FILES="$R/exact__default__k10.json"; for E in qdrant weaviate milvus pgvector; do [ -s $R/${E}__dflt-ef512__k10.json ] && FILES="$FILES $R/${E}__dflt-ef512__k10.json"; done
for spec in "qwen25-3b:Qwen2.5-3B-Instruct-gguf/Qwen2.5-3B-Instruct-q4_k_m.gguf" "llama32-3b:Llama-3.2-3B-Instruct-gguf/Llama-3.2-3B-Instruct-q4_k_m.gguf" "phi4-mini:Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-q4_k_m.gguf"; do
  tag=${spec%%:*}; gg=$M/${spec#*:}; [ -f $R/answers_$tag/DONE_ef512 ] && continue
  $LB/llama-server -m $gg --port 8091 -c 8192 -ngl 99 --jinja -np 1 --no-webui > ../logs/llama_server_${tag}_ef512.log 2>&1 &
  SP=$!; for i in $(seq 1 60); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; sleep 5; done
  echo "== $(date) $tag"; caffeinate -i $PY rag_answer.py nq $tag http://127.0.0.1:8091 $FILES && touch $R/answers_$tag/DONE_ef512
  kill $SP; sleep 5
done
$PY phase_g.py > ../logs/phaseG_rerun.log 2>&1
echo "PHASEF2_DONE $(date)"
