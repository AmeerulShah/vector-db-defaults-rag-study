#!/bin/bash
# Closed-book control for the 170 blind spots of pgvector's fourth build, four models (run a COPY from /tmp). Waits while a database is timed or memory is short; own server on port 8092, reachable from this computer only.
export PATH=/opt/homebrew/bin:$PATH; D=$VDB; cd $D/code; PY=$D/venv/bin/python
LB=$LLAMA_BIN; M=$MODELS
mem() { memory_pressure -Q | awk -F: '/free percentage/{gsub("[ %]","",$2);print $2}'; }
gg() { case $1 in qwen25-3b) echo Qwen2.5-3B-Instruct-gguf/Qwen2.5-3B-Instruct-q4_k_m.gguf;; qwen25-7b) echo Qwen2.5-7B-Instruct-gguf/Qwen2.5-7B-Instruct-q4_k_m.gguf;; llama32-3b) echo Llama-3.2-3B-Instruct-gguf/Llama-3.2-3B-Instruct-q4_k_m.gguf;; phi4-mini) echo Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-q4_k_m.gguf;; esac; }
for m in qwen25-3b llama32-3b phi4-mini qwen25-7b; do [ -s $D/results/phaseV/answers_$m/bge-small__nq__v1__closed.json ] && continue; need=26; [ $m = qwen25-7b ] && need=36
  while [ -f /tmp/timing_now ] || [ -f /tmp/phase_a.hold ] || [ "$(mem)" -lt $need ]; do sleep 10; done
  $LB/llama-server -m "$M/$(gg $m)" --host 127.0.0.1 --port 8092 -c 2048 -ngl 99 --jinja -np 1 --no-webui > ../logs/llama_server_c1.log 2>&1 & SP=$!; for i in $(seq 1 60); do curl -sf http://127.0.0.1:8092/health >/dev/null && break; sleep 2; done
  echo "$(date +%T) $m mem $(mem)%"; $PY closed_book.py $m http://127.0.0.1:8092 2>&1 | tail -2; kill $SP; wait $SP 2>/dev/null; sleep 3; done
echo "PHASEC1_DONE $(date +%T)"
