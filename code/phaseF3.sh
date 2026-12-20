#!/bin/bash
# Phase F3: fourth generator, a larger model (Qwen2.5-7B-Instruct Q4_K_M), on every NQ retrieval run, to show the answer effect holds across model size.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python
LB=$LLAMA_BIN
M=$MODELS; R=$D/results/nq
FILES="$R/exact__default__k10.json"
for E in qdrant weaviate milvus pgvector chroma; do for t in dflt-efdef dfltrep1-efdef dfltrep2-efdef dflt-ef128 dflt-ef512; do [ -s $R/${E}__${t}__k10.json ] && FILES="$FILES $R/${E}__${t}__k10.json"; done; done
tag=qwen25-7b; gg=$M/Qwen2.5-7B-Instruct-gguf/Qwen2.5-7B-Instruct-q4_k_m.gguf
$LB/llama-server -m $gg --port 8091 -c 8192 -ngl 99 --jinja -np 1 --no-webui > ../logs/llama_server_$tag.log 2>&1 &
SP=$!; for i in $(seq 1 60); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; sleep 5; done
echo "== $(date) $tag"; caffeinate -i $PY rag_answer.py nq $tag http://127.0.0.1:8091 $FILES && touch $R/answers_$tag/DONE
kill $SP; sleep 5
$PY phase_g.py > ../logs/phaseG_rerun2.log 2>&1
echo "PHASEF3_DONE $(date)"
