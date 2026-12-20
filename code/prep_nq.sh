#!/bin/bash
D=$VDB; cd $D/code; PY=$D/venv/bin/python
pgrep -f "vecdb/code/prep_nq.sh" | grep -v $$ | grep -q . && { echo already; exit 0; }
[ -f $D/data/nq/meta.json ] || caffeinate -i $PY embed.py nq
$PY nq_answers.py
echo "PREP_NQ_DONE $(date)"
