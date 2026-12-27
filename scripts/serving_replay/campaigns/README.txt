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

Campaign 5 (notebook BW, criterion written 2026-12-25 before any run): blocking toggled within one connector.
  campaign5_runs.txt  85 runs on traceA1200 at a 40 GB host tier. Blocks 1-5 at 0.35x: {offload, offblock,
                      lmcache} x {store-all, store-none}, shuffled within the block (random.Random(20261225)).
                      Blocks 6-8 at 0.2x: the same without offblock store-none. A sixth column is the block id.
  offblock            ../blockstore_connector.py: vLLM's offloading connector, with the one change that the step
                      which submits a save synchronizes the save stream before it returns.
  campaign5.sh        campaign4.sh's launcher (ten quiet minutes before each run, load sampled every 30 s, the
                      same exclusion rule), with the 400-request warm-up of this slice.
  Readings fixed in advance, at 0.35x, on the upper median of time to first token:
    validity  offblock store-none equals offload store-none within the two cells' ranges over runs, and
              offblock store-all reports waits (STOA_BLOCKSTORE). If either fails, the toggle is not what it
              claims and nothing below is read.
    dose      save_ms per measured request under offblock store-all, beside LMCache's store time per request.
    isolated  offblock store-all exceeds offblock store-none by more than the larger of the two cells' ranges.
              Then blocking alone moves time to first token in a connector that is otherwise unchanged, and
              the paper reports that rise and its ratio to the dose beside LMCache's.
    null      the difference is within those ranges. If the dose is at least half of LMCache's, blocking is not
              what separates the two connectors. If it is under a quarter, the test says nothing about
              LMCache's rise, and the paper's claim is worded as a difference between these two connectors.
              Between a quarter and a half we report the numbers and draw neither conclusion.
  Either way the 72.4% / -2.8% contrast is restated from this campaign's own LMCache and offload cells.
  Load sweep (blocks 9-10, added before any run; random.Random(20261226)): the five cells without offblock
              store-none at 0.1x, 0.15x, 0.275x and 0.425x, twice each, each block shuffled across rates. With
              0.2x and 0.35x this gives six rates per cell. No pass or fail is attached: the sweep is reported
              as store-all minus store-none against the offered rate, with the achieved rate and the client's
              send lag, and "near saturation" is then stated as a position on that curve.

Campaign 5 as run (notebook BW, "the host changed", 2026-12-27): after its first run the A6000's GPU was taken
by other jobs for longer than the submission allowed, and the campaign moved to the A100 host before any other
run. Nothing above changes except the host and what follows from it.
  campaign5_a100.sh        the launcher as run: one A100 of four, runs in series, the GPU tier held at the
                           A6000's 4,562 KV blocks (STOA_GPU_BLOCKS), the load gate at 64 (half the cores, as 20
                           was), and the sampler also counting processes on the GPU (a second one excludes a run)
  campaign5_a100_runs.txt  campaign5_runs.txt line for line with every rate multiplied by k, and the A6000 rate
                           kept as a seventh column. k comes from the calibration rule written before the
                           calibration ran: the rate at which this host's no-connector calibration median is as
                           many times its value at 0.05x as the A6000's was at 0.35x (4.64), over 0.35.
  ../../run_blocking_toggle.py  collects the runs and applies the readings above as written; "0.35x" and "0.2x"
                           there mean the mapped rates. Results are not pooled with campaigns 1-4.
