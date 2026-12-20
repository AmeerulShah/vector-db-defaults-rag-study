#!/bin/bash
# Resource footprint per engine every 30 s while a phase runs (index-memory cost axis), plus a watchdog:
# if an engine container dies (e.g. out of memory, exit 137) the waiting client is stopped so the queue moves on; the gap is logged and re-run later.
export PATH=/opt/homebrew/bin:$PATH
L=$VDB/logs/watchdog.log
while pgrep -f 'phaseD.sh|phaseD2.sh|phaseD3.sh|phaseD4.sh|phaseH.sh|phaseX.sh|phaseB_all.sh|phaseE|phaseF' >/dev/null; do
  docker stats --no-stream --format '{{.Name}},{{.MemUsage}},{{.CPUPerc}}' 2>/dev/null | sed "s/^/$(date +%s),/"
  dead=$(docker ps -a --filter status=exited --format '{{.Names}} {{.Status}}' 2>/dev/null | grep -E '^v[qpcwm] ')
  if [ -n "$dead" ] && pgrep -f 'run_sweep.py|run_pilot.py' >/dev/null; then
    echo "$(date) container died: $dead; stopping client: $(pgrep -fl 'run_sweep.py|run_pilot.py' | head -1 | cut -c1-120)" >> $L
    pkill -f 'run_sweep.py|run_pilot.py'; docker rm -f vq vp vc vw vm >/dev/null 2>&1
  fi
  sleep 30
done
