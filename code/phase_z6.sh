#!/bin/bash
# Queue, version 13 (run a COPY from /tmp): rates of guard and uniform effort with the questions of every set, first embedding model and second collection (equal_rates.py). Starts after version 12; one heavy job at a time; the language model is unloaded while the 14 GB VM runs (/tmp/phase_a.hold).
export PATH=/opt/homebrew/bin:$PATH; D=$VDB; cd $D/code
L=/tmp/phase_z6.pid; [ -f $L ] && kill -0 "$(cat $L)" 2>/dev/null && { echo already; exit 0; }; echo $$ > $L
say() { echo "== $(date '+%F %T') $*"; }
free() { while [ -f /tmp/phaseV.pid ] && kill -0 "$(cat /tmp/phaseV.pid)" 2>/dev/null; do sleep 10; done; }
rates() { free; say "rates $*"; [ $3 -ge 12 ] && { touch /tmp/phase_a.hold; sleep 15; }; cp phaseV.sh /tmp/phaseV_y.sh; bash /tmp/phaseV_y.sh rates "$1" "$2" $3 >> ../logs/phaseV_rates.log 2>&1; rm -f /tmp/phase_a.hold; say "done rates $*"; }
while ! grep -q PHASEZ5_DONE ../logs/phase_z.log; do sleep 15; done
rates bge-small "pgvector qdrant" 10
rates marco "pgvector qdrant" 10
rates bge-small "milvus weaviate" 14
rates marco "milvus weaviate" 14
rates bge-small chroma 10
rates marco chroma 10
say PHASEZ6_DONE
