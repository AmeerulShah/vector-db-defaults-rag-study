#!/bin/bash
# Answers queue, version 8 (local models, GPU). Run a COPY from /tmp. In order: remaining Natural Questions lists of the fourth builds, four models; then the denser pgvector graph (tags d32, b16), then TriviaQA and PopQA lists at equal cost (tags v5 and v6) as they appear, also Natural Questions,, Llama 3.2 3B; then the other three models on the TriviaQA and PopQA lists of the first builds (tag v1).
# The client is frozen while a database is timed; the model is unloaded while the 14 GB VM runs (/tmp/phase_a.hold) or when memory is short.
export PATH=/opt/homebrew/bin:$PATH
D=$VDB; cd $D/code; PY=$D/venv/bin/python; LG="../logs/phaseV_bge_A.log ../logs/phaseV_bge-small.log ../logs/phaseV_minilm.log"
LB=$LLAMA_BIN; M=$MODELS
L=/tmp/phase_a.pid; [ -f $L ] && kill -0 "$(cat $L)" 2>/dev/null && { echo already; exit 0; }; echo $$ > $L; SP=""; CUR=""
mem() { memory_pressure -Q | awk -F: '/free percentage/{gsub("[ %]","",$2);print $2}'; }
gg() { case $1 in qwen25-3b) echo Qwen2.5-3B-Instruct-gguf/Qwen2.5-3B-Instruct-q4_k_m.gguf;; qwen25-7b) echo Qwen2.5-7B-Instruct-gguf/Qwen2.5-7B-Instruct-q4_k_m.gguf;; llama32-3b) echo Llama-3.2-3B-Instruct-gguf/Llama-3.2-3B-Instruct-q4_k_m.gguf;; phi4-mini) echo Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-q4_k_m.gguf;; esac; }
timing() { [ -f /tmp/timing_now ] && return 0; a=$(cat $LG 2>/dev/null | grep -c ': load '); b=$(cat $LG 2>/dev/null | grep -c GUARD_RUN_DONE); [ "$a" -gt "$b" ] && pgrep -f 'run_guard.py|lat_repeat.py|equal_cost' >/dev/null; }
stop_srv() { [ -n "$SP" ] && kill $SP 2>/dev/null && wait $SP 2>/dev/null; SP=""; CUR=""; }
srv() { [ "$CUR" = "$1" ] && kill -0 $SP 2>/dev/null && return 0; stop_srv; need=24; [ $1 = qwen25-7b ] && need=34; while [ -f /tmp/phase_a.hold ] || [ "$(mem)" -lt $need ]; do sleep 30; done
  $LB/llama-server -m "$M/$(gg $1)" --port 8091 -c 8192 -ngl 99 --jinja -np 1 --no-webui > ../logs/llama_server_$1_V.log 2>&1 & SP=$!; CUR=$1; for i in $(seq 1 60); do curl -sf http://127.0.0.1:8091/health >/dev/null && return 0; sleep 3; done; }
ask() { # model emb qset tag; returns 0 when every existing list is answered
  srv $1; while timing; do sleep 5; done; echo "== $(date '+%F %T') $1 $2 $3 $4"; : > /tmp/ask.log
  $PY rag_answer_v.py $2 $3 $4 $1 http://127.0.0.1:8091 > /tmp/ask.log 2>&1 & P=$!; S=0; low=0; Y=0
  while kill -0 $P 2>/dev/null; do m_=$(mem); [ "$m_" -lt 10 ] && low=$((low+1)) || low=0
    if [ $low -ge 4 ] || [ -f /tmp/phase_a.hold ]; then echo "$(date +%T) yield mem=$m_%"; kill -CONT $P; kill $P; Y=1; break; fi
    if timing; then [ $S = 0 ] && { kill -STOP $P; S=1; }; else [ $S = 1 ] && { kill -CONT $P; S=0; }; fi; sleep 4; done; wait $P 2>/dev/null
  grep -E "accuracy|ANSWERS_DONE|nothing to do|Error" /tmp/ask.log | tail -12; [ $Y = 1 ] && { stop_srv; return 1; }; grep -qE "ANSWERS_DONE|nothing to do" /tmp/ask.log; }
n() { ls $D/results/phaseV/$1__*__$2.npz 2>/dev/null | grep -v pilot | wc -l | tr -d ' '; }
todo() { [ "$(cat /tmp/pa8_$1_$2_$3_$4 2>/dev/null)" != "$(n $2 $4)" ]; }           # new search results since the last complete answer pass?
one() { todo $1 $2 $3 $4 || return 0; k=$(n $2 $4); [ $k = 0 ] && return 0; ask $1 $2 $3 $4 && echo $k > /tmp/pa8_$1_$2_$3_$4; }
rm -f /tmp/pa8_*
while :; do e=0; grep -q PHASEZ5_DONE ../logs/phase_z.log 2>/dev/null && e=1
  for m in qwen25-3b llama32-3b phi4-mini qwen25-7b; do one $m bge-small nq v1; done; for t in d32 b16; do for m in qwen25-3b llama32-3b phi4-mini qwen25-7b; do one $m bge-small nq $t; done; done; for q in triviaqa popqa nq; do for t in v6 v5; do one llama32-3b bge-small $q $t; done; done; for m in qwen25-3b phi4-mini qwen25-7b; do for q in triviaqa popqa; do one $m bge-small $q v1; done; done
  left=0; for m in qwen25-3b llama32-3b phi4-mini qwen25-7b; do todo $m bge-small nq v1 && left=1; done; for t in d32 b16; do for m in qwen25-3b llama32-3b phi4-mini qwen25-7b; do [ "$(n bge-small $t)" != 0 ] && todo $m bge-small nq $t && left=1; done; done; for q in triviaqa popqa nq; do for t in v6 v5; do [ "$(n bge-small $t)" != 0 ] && todo llama32-3b bge-small $q $t && left=1; done; done; for m in qwen25-3b phi4-mini qwen25-7b; do for q in triviaqa popqa; do todo $m bge-small $q v1 && left=1; done; done
  [ $e = 1 ] && [ $left = 0 ] && break; stop_srv; sleep 45; done
stop_srv; echo "PHASEA8_DONE $(date)"
