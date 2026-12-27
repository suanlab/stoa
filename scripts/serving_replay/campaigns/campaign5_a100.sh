#!/usr/bin/env bash
# Campaign 5 as run (notebook BW, "the host changed"): the A100 host, one GPU, runs in series. campaign5.sh's
# launcher with three changes: the host's paths and GPU, the GPU tier held at the A6000's block count
# (STOA_GPU_BLOCKS) instead of a memory fraction, and the sampler also counts the processes on the GPU.
# A run starts only after the GPU has held < 1500 MiB and the 1-min load average has stayed < 64 for 10
# consecutive minutes (20 checks, 30 s apart): half the cores, as 20 was on the A6000 host's 40. The exclusion
# rule reads load_trace.txt: a run is excluded if any sample during it shows a load above 64 or more than one
# process on the GPU.
cd "$(dirname "$0")"
G=${G:-2}
mkdir -p campaign5
export STOA_ENV=$PWD/env STOA_HF=$PWD/hf GPU=$G GPU_UTIL=0.40 STOA_GPU_BLOCKS=4562 STOA_WARMUP_REQS=400
( while true; do echo "$(date +%s) $(cut -d" " -f1-3 /proc/loadavg) $(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits) $(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l)" >> campaign5/load_trace.txt; sleep 30; done ) &
SAMPLER=$!
trap "kill $SAMPLER" EXIT
quiet() { [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] &&
          awk "{exit !(\$1 < 64)}" /proc/loadavg; }
n=0
while read -r cap c p s wl blk; do
  n=$((n+1)); [ -z "$cap" ] && continue
  [ -e "campaign5/$(printf %02d $n)_cpu$cap/${c}_${p}_x$s.summary.json" ] && continue
  ok=0
  until [ $ok -ge 20 ]; do
    if quiet && [ "$(free -g | awk "NR==2{print \$7}")" -ge $((cap + 40)) ]; then ok=$((ok+1)); else ok=0; fi
    sleep 30
  done
  echo "$n $cap $c $p block$blk start $(date +%s) $(cut -d" " -f1-3 /proc/loadavg)" >> campaign5/load.txt
  CPU_GB=$cap ./run_one.sh "$c" "$p" "$s" "$wl" "campaign5/$(printf %02d $n)_cpu$cap" < /dev/null
  echo "$n end $(date +%s) $(cut -d" " -f1-3 /proc/loadavg)" >> campaign5/load.txt
done < campaign5_a100_runs.txt
echo CAMPAIGN5_DONE
