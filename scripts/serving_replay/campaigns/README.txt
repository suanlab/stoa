Repeat campaigns of notebook BM (2026-11-24/26), each run in a seeded shuffled order so policy and time are
not confounded. campaign.sh reads a run list (one run per line: CPU_GB CONNECTOR POLICY SPEED WORKLOAD) and
runs each through ../run_one.sh into its own directory NN_cpuCPU_GB, so repeats never overwrite each other.
It was run as campaign.sh with campaign1_runs.txt, then with campaign2_runs.txt and campaign3_runs.txt
(the list name and the output directory edited in a copy of the script).
  campaign1_runs.txt  46 runs: traceA600 at 120 GB (both connectors x store-all / oracle at 0.35x and 0.2x,
                      and the causal long-prompt rule at 0.35x), traceA1200 at 40 GB at 0.35x
                      (store-all / store-none) -- random.Random(20261124).shuffle
  campaign2_runs.txt  24 runs: coder600 at 160 GB, and traceA600 with no connector; the 8 offloading runs
                      at 160 GB died at start-up allocating pinned host memory -- random.Random(20261125)
  campaign3_runs.txt  12 runs: coder600 at 120 GB, both connectors x store-all / oracle at 0.12x

Campaign 4 (notebook BR, 2026-11-29/30): moving against static host tiers inside vLLM's offloading connector.
  campaign4_runs.txt  24 runs: per host-tier size (40, 120 GB), four blocks of {offload store-all (the stock
                      recency tier), offstatic static, offstatic prior} in shuffled order; a sixth column is
                      the block id
  campaign4.sh        as run on the shared GPU host: a run starts only after GPU 1 has held < 1,500 MiB and the
                      1-minute load average has stayed < 20 for ten minutes; load.txt and load_trace.txt record
                      the load, and run_write_contract.py excludes a run with any sample above 20. The plans
                      (plan_static_40.json, plan_static_120.json) come from ../plan_static.py on the slice
                      --start 10000 --n 600 --warmup 200; the collector regenerates and compares them.
