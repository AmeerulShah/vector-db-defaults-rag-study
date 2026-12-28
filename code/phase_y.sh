#!/bin/bash
# Night queue, version 7: Milvus needs more than 10 GB while it builds its graphs, so it runs in the 14 GB VM; the models answer the equal-cost lists before the next long block; least needed runs last (run a COPY from /tmp). New: the guard against more effort for all at the same cost, one fresh build per product (equal_cost.py, tag v3). The runs that need the 14 GB VM (and stop the language model) come last. One heavy job at a time; in-memory builds only while the database VM is off;
# only Weaviate needs the 14 GB VM, and then the language model is unloaded (/tmp/phase_a.hold).
export PATH=/opt/homebrew/bin:$PATH; D=$VDB; cd $D/code; PY=$D/venv/bin/python; export NT=8; T=$D/results/phaseT
L=/tmp/phase_y.pid; [ -f $L ] && kill -0 "$(cat $L)" 2>/dev/null && { echo already; exit 0; }; echo $$ > $L
mem() { memory_pressure -Q | awk -F: '/free percentage/{gsub("[ %]","",$2);print $2}'; }
ready() { while [ "$(mem)" -lt $1 ] || [ "$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')" -lt 25 ]; do sleep 20; done; }
say() { echo "== $(date '+%F %T') $*"; }
eng() { say "engines $*"; [ $4 -ge 12 ] && { touch /tmp/phase_a.hold; sleep 15; }; cp phaseV.sh /tmp/phaseV_y.sh; bash /tmp/phaseV_y.sh run "$1" "$2" $3 $4 >> ../logs/phaseV_$1.log 2>&1; rm -f /tmp/phase_a.hold; say "engines done $*"; }
eq() { say "equal cost $*"; [ $2 -ge 12 ] && { touch /tmp/phase_a.hold; sleep 15; }; cp phaseV.sh /tmp/phaseV_y.sh; bash /tmp/phaseV_y.sh equal "$1" v3 $2 >> ../logs/phaseV_bge-small.log 2>&1; rm -f /tmp/phase_a.hold; say "equal cost done $*"; }
fa() { ready 28; say "$*"; caffeinate -i $PY "$@" 2>&1 | tail -2; }
ans() { say "waiting for the answers to the equal-cost lists"; for i in $(seq 1 120); do left=0; for e in pgvector qdrant milvus chroma weaviate; do [ -s $D/results/phaseV/bge-small__${e}__v3.npz ] || continue; for m in qwen25-3b qwen25-7b llama32-3b phi4-mini; do [ -s $D/results/phaseV/answers_$m/bge-small__nq__v3__${e}_U512.json ] || left=1; done; done; [ $left = 0 ] && break; sleep 20; done; say "answers done ($left left)"; }
while [ -f /tmp/phaseV.pid ] && kill -0 "$(cat /tmp/phaseV.pid)" 2>/dev/null; do sleep 10; done
eq "weaviate milvus" 14
ans
eng marco weaviate v1 14
eng minilm "pgvector qdrant milvus" v1 14
fa phase_t_top3000all.py minilm nq
for b in 0 1 2; do fa phase_t_transfer.py $b marco marco; fa phase_t_transfer.py $b minilm nq; done
eng marco chroma v1 10
for b in 0 1 2; do fa phase_t_transfer.py $b marco marco; done
say MAIN_DONE
eng minilm weaviate v1 14
eng minilm chroma v1 10
for b in 0 1 2; do fa phase_t_transfer.py $b minilm nq; done
say PHASEY5_DONE
