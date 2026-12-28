#!/bin/bash
# Queue, version 12 (run a COPY from /tmp). A guard that repeats 10% of the searches against the uniform effort that costs the same, on every question set and collection (run_guard.py, tag v5: default, EQ, 512); pgvector with a denser graph. One heavy job at a time.
# 10 GB VM first (the language model may work beside it), 14 GB VM last (then it is unloaded: /tmp/phase_a.hold).
export PATH=/opt/homebrew/bin:$PATH; D=$VDB; cd $D/code; PY=$D/venv/bin/python; export NT=8
L=/tmp/phase_z5.pid; [ -f $L ] && kill -0 "$(cat $L)" 2>/dev/null && { echo already; exit 0; }; echo $$ > $L
mem() { memory_pressure -Q | awk -F: '/free percentage/{gsub("[ %]","",$2);print $2}'; }
ready() { while [ "$(mem)" -lt $1 ] || [ "$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')" -lt 25 ]; do sleep 20; done; }
say() { echo "== $(date '+%F %T') $*"; }
free() { while [ -f /tmp/phaseV.pid ] && kill -0 "$(cat /tmp/phaseV.pid)" 2>/dev/null; do sleep 10; done; }
eng() { free; say "engines $*"; [ $4 -ge 12 ] && { touch /tmp/phase_a.hold; sleep 15; }; cp phaseV.sh /tmp/phaseV_y.sh; bash /tmp/phaseV_y.sh run "$1" "$2" $3 $4 >> ../logs/phaseV_$1.log 2>&1; rm -f /tmp/phase_a.hold; say "engines done $*"; }
five() { MODES="EQ,U512" eng "$1" "$2" v5 $3; }
fa() { ready 28; say "$*"; caffeinate -i $PY "$@" 2>&1 | tail -2; }
eq() { free; say "equal cost $*"; touch /tmp/phase_a.hold; sleep 15; cp phaseV.sh /tmp/phaseV_y.sh; bash /tmp/phaseV_y.sh equal "$1" $2 $3 >> ../logs/phaseV_bge-small.log 2>&1; rm -f /tmp/phase_a.hold; say "equal cost done $*"; }
six() { MODES="EQ,U512" eng "$1" "$2" v6 $3; }
eq2() { free; say "equal cost, second embedding model: $*"; [ $4 -ge 12 ] && { touch /tmp/phase_a.hold; sleep 15; }; cp phaseV.sh /tmp/phaseV_y.sh; bash /tmp/phaseV_y.sh equal2 "$1" "$2" $3 $4 >> ../logs/phaseV_minilm.log 2>&1; rm -f /tmp/phase_a.hold; say "done $*"; }
while ! grep -q PHASEZ_DONE ../logs/phase_z.log; do sleep 15; done      # after version 11
eq2 minilm "pgvector qdrant" v5 10
eq2 minilm "milvus weaviate" v5 14
eq2 minilm chroma v5 10
say PHASEZ5_DONE
