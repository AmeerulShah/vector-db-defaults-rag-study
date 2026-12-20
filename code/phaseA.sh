#!/bin/bash
# Paper 4 phase A (2026-12-19): embed SciFact, NFCorpus, TREC-COVID (bge-small) and all four BEIR sets (bge-base).
D=$VDB; cd $D/code; LOG=$D/logs/phaseA_2026-12-19.log; mkdir -p $D/logs
PY=$D/venv/bin/python
for job in "scifact" "nfcorpus" "trec-covid" "fiqa BAAI/bge-base-en-v1.5" "scifact BAAI/bge-base-en-v1.5" "nfcorpus BAAI/bge-base-en-v1.5" "trec-covid BAAI/bge-base-en-v1.5"; do
  set -- $job; tag=$1; [ -n "$2" ] && tag="$1__$(basename $2)"
  [ -f "$D/data/$tag/meta.json" ] && continue
  while [ "$(memory_pressure | awk -F: '/free percentage/{gsub("%","",$2); print int($2)}')" -lt 15 ]; do sleep 300; done
  [ "$(df -g / | awk 'NR==2{print $4}')" -lt 25 ] && { echo "$(date) STOP disk" >> $LOG; exit 3; }
  echo "$(date) START $job" >> $LOG
  caffeinate -dimsu $PY embed.py $job >> $LOG 2>&1
  echo "$(date) END $job rc=$?" >> $LOG
done
echo "$(date) PHASE_A_DONE" >> $LOG
