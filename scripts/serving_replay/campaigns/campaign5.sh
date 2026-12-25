#!/usr/bin/env bash
# Blocking toggled within the offloading connector (notebook BW): blocks of cells in shuffled order, so
# each block shares the host's conditions. Shared host: a run starts only after GPU 1 has held < 1500 MiB and
# the 1-min load average has stayed < 20 for 10 consecutive minutes (20 checks, 30 s apart). load.txt logs the
# load before each run; load_trace.txt samples it every 30 s throughout (the exclusion rule reads it).
cd "$(dirname "$0")"
mkdir -p campaign5
export STOA_ENV=$HOME/stoa_c1/env STOA_HF=$HOME/stoa_c1/hf GPU=1 GPU_UTIL=0.53 STOA_WARMUP_REQS=400
( while true; do echo "$(date +%s) $(cut -d" " -f1-3 /proc/loadavg) $(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" >> campaign5/load_trace.txt; sleep 30; done ) &
SAMPLER=$!
trap "kill $SAMPLER" EXIT
quiet() { [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] &&
          awk "{exit !(\$1 < 20)}" /proc/loadavg; }
n=0
while read -r cap c p s wl blk; do
  n=$((n+1)); [ -z "$cap" ] && continue
  ok=0
  until [ $ok -ge 20 ]; do
    if quiet && [ "$(free -g | awk "NR==2{print \$7}")" -ge $((cap + 40)) ]; then ok=$((ok+1)); else ok=0; fi
    sleep 30
  done
  echo "$n $cap $c $p block$blk start $(date +%s) $(cut -d" " -f1-3 /proc/loadavg)" >> campaign5/load.txt
  if [ "$c" = offstatic ]; then export STOA_PLAN=$HOME/stoa_c1/plan_static_$cap.json; else unset STOA_PLAN; fi
  CPU_GB=$cap ./run_one.sh "$c" "$p" "$s" "$wl" "campaign5/$(printf %02d $n)_cpu$cap"
  echo "$n end $(date +%s) $(cut -d" " -f1-3 /proc/loadavg)" >> campaign5/load.txt
done < campaign5_runs.txt
echo CAMPAIGN4_DONE
