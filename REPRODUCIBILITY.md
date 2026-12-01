# Reproducibility package

Every number in the paper is produced by a script in this repository from public data. This file maps
each claim to the command that regenerates it, states what is and is not calibrated, and lists the
controls that are wired into the harness.

PVLDB's Experiment, Analysis & Benchmark category requires authors "to make available all experimental
data and related software (there are no excuses)"; the artifacts below are that package.

> **This package accompanies the PVLDB Volume 20 submission (Experiment, Analysis & Benchmark).** Every
> result in that paper regenerates on CPU from public data, with no API key. The LLM-dependent rows
> below (LoCoMo, the representation pilot) back the earlier PVLDB version, git tag
> `pvldb-final-2026-09`, and are **not in this paper**; they are kept for the record and marked.

## 1. Environment

CPU for everything except two hardware measurements. Every replay, ladder and sweep runs on CPU
against a trace and the tiering simulator. Two raw measurements need a CUDA host and are not
bit-reproducible: the block-move timings (`measure_tier_costs.py`, §AX) and the vLLM + LMCache tier
probe (`measure_serving_tiers.py`, §BE). Their raw per-repetition numbers are committed
(`experiments/tier_costs_a100.json`, `serving_tiers_a100.json`), and the summaries the paper uses are
recomputed from them on CPU. The GPU environment that produced them is in `requirements-gpu.txt`.

```bash
# poppler-utils (pdftotext, pdfinfo, pdffonts) for the checker: apt-get install poppler-utils
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # every package pinned, transitive ones included
pip install -e . --no-deps             # the package itself, without re-resolving the pins
pytest -q                    # 333 tests, ~3 min; torch-gated tests skip cleanly without torch

# Or, without the lock (looser, not the reference versions):
#   pip install -e ".[dev,rl,eval,figures]"
```

Reference machine: 112 CPU cores, 502 GB RAM, Python 3.10, torch 2.13 (CPU), numpy 2.2.
The long-running items below are marked with wall-clock times observed there.

## 2. Data

All trace sources are public and fetched by script. Neither requires credentials.

```bash
# Mooncake traces — Qin et al., FAST'25 (arXiv:2407.00079). Pinned to commit 3cca71d, the commit
# data/SHA256SUMS was recorded from; `make data-check` verifies all three. A `main`-branch URL
# would fail that check the day upstream changes a file.
curl -sL -o data/mooncake_conversation_trace.jsonl https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/conversation_trace.jsonl
curl -sL -o data/mooncake_toolagent_trace.jsonl    https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/toolagent_trace.jsonl
curl -sL -o data/mooncake_synthetic_trace.jsonl    https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/synthetic_trace.jsonl   # the control

# kv-cache-tester agentic traces (~130 MB for 200 conversations)
python3 -c "from stoa.kvct import download; download(200)"

# LoCoMo (auto-downloads on first use)
python3 -c "from stoa.eval.locomo import load_locomo; load_locomo()"
```

`data/` is gitignored; nothing here is redistributed.

## 3. Retracted claims

**Five claims have been retracted and two more falsified.** Each produced a plausible aggregate; none
was caught by a check that did not compare a reported quantity against what it was arithmetically able
to be. They are listed here rather than in an appendix because the retraction record is the part of this
artifact most likely to transfer.

A five-reviewer simulation (2026-08-13) falsified this work's original central claim. The details are in
`docs/claims_dependency.md` §I; three defects in our own experiment design produced it:

| retracted | why |
|---|---|
| "Mooncake omits request timing" | it does not; our loader discarded the `timestamp` field (fixed) |
| "AUC 0.43–0.64 vs 0.95, two regimes" | a trace-length artifact; at matched length both reach 0.81–0.93 |
| "learning captures 66–88% of headroom on agent traces" | reverses to −48% at 150 conversations; the 40/70-conversation samples were nested prefixes of a heterogeneous corpus |

A second adversarial pass (2026-08-18) retracted two more, and a re-verification pass (2026-08-26)
falsified two claims of what was then §5.3 outright:

| retracted / falsified | why |
|---|---|
| **RETRACTED** "ranking does not convert into placement" (the *decoupling* result, this paper's second framing) | normalized against a hindsight oracle a causal policy cannot reach: 45–46% of blocks have no pre-split access, and they carry 95% of the oracle's advantage — 97% in an earlier revision, which mixed two reference frames (`docs/claims_dependency.md` §T, §U, §AN) |
| **RETRACTED** "LRB sits below ARC at all 8 operating points" | the LRB training buffer was truncated to its tail, giving constant labels at 11 of 13 fits (`distinct_y=1`); the column measured **random eviction**, not LRB (§V) |
| **FALSIFIED** "FCFS captures ~90% of what is reachable" | 87.4% on conversation but **50.2%** on toolagent (§AC); **withdrawn** with the leaky arrival design (§AP) |
| **FALSIFIED** "shuffling the arrival order costs under three points" | 3.3 points on conversation but **14.1** on toolagent (§AC); **withdrawn** with the leaky arrival design (§AP) |

The last two were found only because three artifacts the paper cited **predated a fix to the code that
produced them** — two of them denominators. Nothing in the pipeline compared an artifact's mtime against
its source modules; `scripts/check_paper_numbers.py` now does (`DEPENDS_ON`), and that guard immediately
found three more stale artifacts.

Both §AC falsifications were themselves measured on an arrival-time design that a 2026-10 audit found
leaky: its training labels counted accesses after the split, its train/eval cut differed from its
billing split, and its belief magnitudes were the evaluation blocks' true future counts. Their numbers
(87.4%, 50.2%, 14.1 points) are therefore withdrawn rather than corrected, as are the "learned ranker
captures less than FCFS" reading and the "timing recovers nothing on the synthetic control" reading
(`docs/claims_dependency.md` §AP; the fix is `src/stoa/causal.py`).

Re-verifying that fix (2026-10-19, §AQ) found its first-come-first-served arm held every new block at the
mean pre-split reuse while the learned and shuffled arms used the spread distribution, so the "order"
comparison was mostly a magnitude comparison; "FCFS leads the ranker by 2–26 points" and its exposure-time
explanation are withdrawn too.

Then the online-admission experiment (2026-10-19, §AS) found that every version billed a new block's
creation, a compulsory miss no tier can serve, as a read from its tier. `Workload.future_counts` now
excludes it and every artifact was regenerated; the oracle's advantage was inflated about 3x.

Then a review question (2026-10-27, §AZ) found that the split-time "ceiling" itself was a tie rule: it
placed visible blocks that are never read again ahead of new blocks, and parking them last moves it from
20.4% / 15.3% to 77.8% / 76.2% (tier-only). The "84.4% / 87.6% unreachable" headline and every ratio
against that ceiling (2.3–4.9x for the estimated prior, 1.5–15.2x on Bailian) are withdrawn as
interpretations; the artifacts that compute them remain and are correct as computations.

Anything in `experiments/` predating 2026-11-06 should be read against §I, §T–§V, §AC, §AP–§AS and §AZ
before use. What survives: 92.8% / 95.0% of the blocks visible at the split are dead; the tie rule for
blocks without evidence moves a clairvoyant split-time reference by 48–63 points; knowing which seen
blocks are dead is worth as much as knowing their futures, and a seen-once rule captures 39.2% / 43.3%
(`run_evidence_ladder.py`); online, a multi-tier LRU captures 84.5% / 87.7% with free moves, and at
measured move prices (0.75–1.87x one read plus one write) under five ledgers nothing that moves blocks
beats the static frequency heuristic (`run_reactive_cost.py`, `run_migration_ledger.py`, §AV–§AY).

## 3b. Environment, and what is hand-rolled

```bash
pip install -r requirements-lock.txt     # exact versions every paper number came from
```

`pyproject.toml` keeps loose lower bounds so the package stays installable; the lockfile is the
provenance record. The reference environment is Python 3.10 with torch 2.13.0+cpu, numpy 2.2.6,
httpx 0.28.1, pytest 9.1.1, matplotlib 3.10.9.

**scipy, scikit-learn and LightGBM are absent by design.** Fisher's exact test, exact McNemar and the
power simulations (`src/stoa/stats.py`), the gradient-boosted trees of the capacity ladder
(`src/stoa/gbdt.py`), and every cache policy (ARC, LeCaR, CACHEUS, LRB) are reimplementations with **no
library fallback path** — there is no `try: import scipy` anywhere. A committee member who has those
libraries installed therefore gets identical numbers; nothing in this artifact silently switches
implementation based on what is present. That removes a class of environment dependence, but it also
means the GBDT rung is not `HistGradientBoostingRegressor`: 200 depth-4 trees over 64 quantile bins with
no early stopping, against sklearn's leaf-wise 31-leaf default with an auto-enabled 10% holdout above
10k rows. The ladder trains on 30k–55k rows, so the two would differ materially.

**Determinism.** Every RNG is a local `random.Random(seed)`; `random.seed()` is called nowhere, so no
process-order-dependent global feeds a number. `scripts/run_capacity_ladder.py` pins
`torch.set_num_threads(1)`. The LLM-backed results (LoCoMo, representation axis) cannot be bit-reproduced
— they depend on a hosted model at `temperature=0`, which pins sampling but not the served weights.

**Cost.** `run_locomo_powered.py --judge` issues roughly 7,200 chat completions and
`run_representation_axis.py --judge` roughly 2,400, plus embeddings. At gpt-4o-mini list pricing that is
about **$3–5** and **$1** respectively. Everything else in this artifact is CPU-only and free.

## 3c. The artifact link

The repository has been **public since 2026-09-13** at `https://github.com/suanlab/stoa`, and the paper
links it through `\artifacturl` in `paper/main.tex`. Verify it the way a reviewer sees it, with no
GitHub session:

```bash
STOA_CHECK_URL=1 python3 scripts/check_paper_numbers.py   # fetches the URL with no credentials
curl -sSo /dev/null -w '%{http_code}\n' https://github.com/suanlab/stoa   # must print 200
```

Checking while logged in tests your own access, not a reviewer's.

## 4. Claim → command → artifact

| Paper claim | Command | Artifact |
|---|---|---|
| **Table 2, both sources**: requests, one-time share (75.8 / 78.5% Mooncake, 15% agentic at 40 conversations), mean reuse, blocks per request; the agentic one-time share across 20–200 conversations (7.5–21%) | `python3 scripts/run_source_stats.py` (needs the kv-cache-tester download) | `experiments/source_stats.json` |
| Headroom by trace length: 82.9% / 86.4% at 1,500 requests → **93.5% / 91.8%** at full length (conversation / toolagent), creation accesses unbilled (§AS) | `python3 scripts/run_headroom_by_length.py` | `experiments/headroom_by_length.json` |
| **RETRACTED (§T, §U)** — decoupling grid: AUC 0.57→0.93 while captured stays in [+0.8%, +2.9%]. The denominator was an unreachable oracle; see the arrival rows below | `for n in 1500 6000 12031 23608; do python3 scripts/train_session_features.py --requests $n --out experiments/superseded/mooncake_session_rq2_full$n.json; done` (record only) | `experiments/mooncake_length_sweep.json`, `mooncake_session_rq2_full{12031,23608}.json` |
| **RETRACTED** — kvct think-time capture; sign reverses with sample size (Table 3, left column: +88 / +75 / −9 / −48% at 40 / 70 / 100 / 150 conversations) | `python3 scripts/train_kvct_placement.py --convs 40 --out experiments/kvct_placement_fixed.json`, then the same with `--convs 70`, `100` and `150` writing `experiments/kvct_placement_n70.json`, `experiments/kvct_placement_n100.json` and `experiments/kvct_placement_n150.json` | `kvct_placement_n150.json` (−48%) vs `kvct_placement_fixed.json` (+88%) |
| Reactive tiering on Mooncake, full traces (75–99% of Belady on toolagent, 40–94% on conversation) | `python3 scripts/run_reactive_real.py` (defaults to the full trace) | `experiments/reactive_real_full.json` |
| ARC meets the envelope at 5%/10% tiers only; adapts on 3.5–7.3% of misses | same run — `arc`, `arc_over_belady`, `arc_ghost_hit_rate_of_misses` columns | `experiments/reactive_real_full.json` |
| **RETRACTED (§V)** — "LRB below ARC at all 8 operating points": the training buffer was truncated to its tail, so labels were constant and eviction was random. Fixed (sliding window + uniform subsample, hard failure on zero label variance) and re-run | `python3 scripts/run_reactive_real.py --lrb` (~35 min) | `experiments/reactive_real_full_lrb.json` |
| **Historical; the ceiling reading is withdrawn (§AZ)** — **Arrival-time admission** (§V-C; §AP–§AS): order arms on one magnitude multiset and magnitude arms (constant mean, median), both tie conventions, full action space. Production order arms: 38.2–41.5 / 38.9–41.5% (behind), 53.1–55.3 / 56.6–58.1% (ahead), against a 15.6 / 12.4% split ceiling | `python3 scripts/run_arrival_admission.py` | `experiments/arrival_admission.json` |
| **Historical; the ceiling reading is withdrawn (§AZ)** — **Tier-only control** (§V-C, §AR): the same ceiling and arms with placement restricted to the tier. Split ceiling 20.4 / 15.3%; order arms 14.3–19.6 / 15.1–19.4% (behind), 38.7–42.3 / 44.3–46.8% (ahead); median arm 0.0 (behind) | `python3 scripts/run_tier_only.py` | `experiments/tier_only.json` |
| **Estimated prior for unseen blocks** (§V-C, §AS): a new block's expected reuse vs a seen-once block's, from a pseudo-split in the prefix; tie-invariant. Hazard-new / hazard-all: 58.2 / 69.7% (conversation), 61.1 / 68.8% (toolagent); tier-only 47.0 / 56.9% and 51.7 / 54.8% | `python3 scripts/run_hazard_prior.py [--tier-only]` | `experiments/hazard_prior.json`, `hazard_prior_tier.json` |
| **Online admission replay** (§V-C, §AT H6, §AV): the order, magnitude and hazard arms replayed request by request from the heuristic's starting state, tier-only, with free and read+write-priced migration. Free migration: up to 57.3% (hazard-new 51.2 / 54.9%, new-behind); read+write: no arm above 0.0, the cost-aware variant included (hazard-new −199.0 / −204.1%); the hazard arm keeps 70% of its static gain only below 7.3% / 7.2% of the read+write price | `python3 scripts/run_online_admission.py` | `experiments/online_admission.json` |
| **Reactive policies on the same metric** (§V-C, §AV): replay with no moves (asserted equal to the heuristic), multi-tier LRU, and cache-on-second-hit. LRU 84.5 / 87.7% free, −400.5 / −401.4% priced; second-hit −6.2 / −2.8% free | `python3 scripts/run_reactive_cost.py` | `experiments/reactive_cost.json` |
| **Measured migration price** (§V-C, §AX): block moves timed on one A100 80GB PCIe Gen4 x16 host, six runs, 64 MiB block (8B shape, 512 tokens). GPU↔CPU moves cost 0.75–1.87× the read+write price the replay assumes, synchronous or overlapped (the two copy directions did not overlap on this host); demotion to its rotational RAID disk 0.90–1.46×; at least 10× the hazard arm's break-even. Remote RDMA not measured | raw timings: `python3 scripts/measure_tier_costs.py --dir <disk-tier dir> --out run.json` on a CUDA host (hardware-specific; not bit-reproducible); analysis: `python3 scripts/run_measured_migration.py [--collect run*.json]` (no GPU) | `experiments/tier_costs_a100.json` (raw), `measured_migration.json` |
| **Migration ledgers** (§V-C, §AY): the online policies billed under four ways a hierarchy charges a move (read+write; promotion credited to the serving read; clean lower copies kept; write-through at creation). LRU −401.4 to −353.2% on production under every one; no production policy breaks even above 0.28 of the assumed price (measured 0.75–1.87); only synthetic second-hit turns positive (2.6 / 4.5%) under the copy-keeping ledgers | `python3 scripts/run_migration_ledger.py` (~1 min) | `experiments/migration_ledger.json` |
| **Blocks without evidence** (§V-A–C, §AZ, §BA): dead share of visible blocks, the clairvoyant split-time reference under both tie rules, and the evidence ladder (seen-once rule, dead-known, visible futures), splits 0.3–0.7, tier-only and all actions. 92.8 / 95.0% dead at the midpoint; reference 20.4 / 15.3% (dead first) vs 77.8 / 76.2% (dead last); seen-once rule 39.2 / 43.3% | `python3 scripts/run_evidence_ladder.py` (~1.5 h); `run_ceiling_ties.py` (~15 min, incl. the exhaustive toy check); `run_reuse_split.py` | `experiments/evidence_ladder.json`, `ceiling_ties.json`, `reuse_split.json` |
| **Blocks without evidence, external** (§V-C, §BA): the ladder on Alibaba's four Qwen traces, split 0.5, tier-only | `python3 scripts/run_evidence_ladder.py --bailian` (data per `data/README.md`) | `experiments/evidence_ladder_bailian.json` |
| **Prefix validity of per-block billing** (§III, §BD): hash-chain check (each block id fixes its predecessor) and per-block vs prefix-usable hit rates for LRU and Belady; no hit whose prefix missed | `python3 scripts/run_prefix_validity.py` (~2 min) | `experiments/prefix_validity.json` |
| **Serving stack** (§V-E, §BE): time to first token by tier in vLLM 0.11 + LMCache 0.3.9 (8B model, A100 PCIe Gen4, rotational RAID disk read cold), and per-block costs; host load 2.56 ms, store 2.94 ms, recompute 41.0 ms, cold-disk load 45.4 ms per 512-token block | raw runs: `measure_serving_tiers.py --mode {none,cpu,disk} [--disk-cold]` on a CUDA host (hardware-specific); summary: `python3 scripts/run_serving_tiers.py [--collect DIR]` | `experiments/serving_tiers_a100.json` |
| **Measured latency table** (§V-E, §BE): the ladder and online LRU rerun with the serving costs, remote tier swept; conclusions unchanged | `python3 scripts/run_measured_table.py` (~3 min) | `experiments/measured_table.json` |
| **Why: departure from the independent reference model** (§V-B, §BF, §BJ; twenty shuffle seeds and chunk shuffles of 100/1,000/3,000 requests; the window sweep also at fixed byte capacity): H1 Robbins/Good–Turing vs actual reuse with a shuffled-order control; H6 dead share and ladder vs evaluation window; H2 age-based rules (registered rule rejected) | `python3 scripts/run_irm_departure.py [--bailian]`, `run_horizon.py`, `run_age_rules.py [--bailian]` | `experiments/irm_departure*.json`, `eval_window.json`, `age_rules*.json` |
| **Ski rental and predicted break-even** (§V-D, §BG): rent-or-buy promotion across a price grid; H3 rejected (−40.7 to −97.2% in the measured band); cascade-aware variant −4.1 to −16.8%; prefix-replay break-even 19–33% low | `python3 scripts/run_ski_rental.py` (~1 min) | `experiments/ski_rental.json` |
| **Reservation and sessions** (§V-A, §V-B, §BH): newsvendor reference (visible futures + mean arrival future) recovers 52.4% of the dead-last-to-exhaustive gap on toys and equals dead-last on production; session-level age within a point of block age | `python3 scripts/run_reservation.py` (~7 min), `run_session_age.py` (~1 min) | `experiments/reservation.json`, `session_age.json` |
| **Tie rule across capacities** (§V-A, §BI, §BJ): the bounded tiers scaled together by 0.1–1.5; with dead-known and the live-visible/GPU-slot counts (deadness = every visible future while the live blocks fit; ≤1.9 points apart on production past that); the tie rule moves the reference 30–72 points on production (smallest at the smallest tiers); the oracle's advantage is 32.6 / 16.2 ms of block reads per post-split request at our capacities | `python3 scripts/run_ties_by_capacity.py` (~2 min) | `experiments/ties_by_capacity.json` |
| **One physical ledger; prices by path** (§V-A, §V-D, §BJ): every policy billed for storing each new block from the GPU and every static policy for its split-time rearrangement, prices split into GPU↔host (measured) and remote/disk (unmeasured). In the measured band LRU loses 46–333% on production, realizing the seen-once rule 37–160%; with GPU↔host at 0.75 LRU pays only if remote moves cost under 0.02–0.23 of read+write | `python3 scripts/run_physical_ledger.py` (~2 min) | `experiments/physical_ledger.json` |
| **LRB seeds** (§V-H, §BJ): both repairs, ten seeds, 2% tier; the registered "below ARC at all eight" fails there (1–2 of 10 seeds reach ARC in three of four trace–repair pairs) | `python3 scripts/run_lrb_seeds.py` (~40 min, 36 workers) | `experiments/lrb_seeds.json` |
| **A published evaluator's matching rule** (§6, §BK): PrefixSim (the open simulator of arXiv 2609.28870) at commit 160d5f8 with `scripts/patches/prefixsim_first_miss.patch`, which adds hits counted up to a request's first miss (vLLM / SGLang matching) beside its own count; both its public traces at dataset revision ba89a34. RandomCompute's lead over LRU at 16k blocks on freeinference: +10.4 → −19.6 points; the patch agrees with PrefixSim's own hole dump to 1e-6 | `make reproduce-prefixsim` (build + ~0.3 GB download + ~3 h on 8 jobs; toolchain in the script's docstring); `collect` alone rebuilds the artifact from a run directory | `experiments/prefixsim_matching.json` |
| **An independent implementation of the reaction policies** (§8.2, §BL): libCacheSim's LRU, LFU, ARC, LeCaR, CACHEUS, S3-FIFO, SIEVE, W-TinyLFU and Belady on our two Mooncake traces at our four tier sizes, inside PrefixSim, both hit counts. LRU/ARC/SIEVE agree with ours within 0.6 points of Belady; its LFU forgets counts on eviction (ours keeps them) and scores up to 14.7 lower, which reverses two §5.9 claims at the 2% tier only | `python3 scripts/run_prefixsim_audit.py mooncake DIR` after `setup` (seconds) | `experiments/prefixsim_mooncake.json` |
| **The tie rule in a published evaluator outside KV caching** (§5.2, §BP): Cori (IPDPS'21) at GTkernel/cori-sim@ca2ef92, unmodified, under Python 2.7 / numpy 1.16.5, on its nine bundled traces; only the order among pages with equal binned counts changes (published unstable argsort, first-touch first, last first, five random). The cut falls inside a tie in 1,885 of 1,970 over-capacity periods; slowdowns move by up to 55.0 points; the best period moves on 6 of 9 traces; the best period's runtime by up to 6.4% (the paper's headline gap is 3%) | `make reproduce-cori` (clone + ~1 h on 48 cores; a Python 2.7 with numpy); `run_cori_tie_audit.py` alone re-derives the summary | `experiments/cori_ties.json` |
| **Store admission inside a serving stack** (§7.2, §BM): a 1,200-request slice of Alibaba traceA (400 warm-up) and a 600-request slice (200) replayed open-loop into vLLM 0.11 + DeepSeek-R1-Distill-Llama-8B on one RTX A6000 (PCIe Gen3), fresh server per run, host tier 40 or 120 GB, through LMCache 0.3.9 (store blocks the step) or vLLM's OffloadingConnector (asynchronous), with store-all / clairvoyant oracle / store-none sent per request; registered predictions held: the blocking path's oracle gain exceeds the store time it removes and grows with load, the asynchronous path's is under 5% where both rules reach the same host hit ratio (120 GB). Per-block prices on that GPU from `measure_serving_tiers.py`: store 8.3, load 5.5, recompute 73.1 ms. A second engine, SGLang 0.5.10.post1 HiCache with the same GPU pool: its three write policies; three of four registered predictions failed because `write_through_selective` counts a request's own completion as a second access; storing at completion rather than at creation lowers mean TTFT by 8.8% (median 17–23%; three runs) at 120 GB / 0.35x with equal hits. Replicates at 120 GB / 0.35x move a cell 0.8–5.8% | raw runs: `scripts/serving_replay/make_workload.py` (workloads from `data/bailian_qwen_traceA_blksz_16.jsonl`; digests in the artifact), then `STOA_ENV=… STOA_HF=… [SGL_ENV=… CUDA_HOME=…] scripts/serving_replay/matrix.sh {1,2,sgl,rep} DIR` on a CUDA host (~13 h); summary: `python3 scripts/run_write_contract.py [--collect DIR]` | `experiments/write_contract_a6000.json` |
| **Modern baselines** (§V-E, §BB): S3-FIFO, SIEVE, W-TinyLFU beside Belady, LRU and ARC at the four tier sizes; never above the best plain rule | `python3 scripts/run_modern_baselines.py` (~1 min) | `experiments/modern_baselines.json` |
| **Seeds and baseline fairness** (§8.2, §BS): LeCaR/CACHEUS over ten seeds, LFU with a bounded ghost list, W-TinyLFU with a 4-bit Count-Min sketch | `python3 scripts/run_baseline_fairness.py` (~3 min) | `experiments/baseline_fairness.json` |
| **Exposure confound**: blocks arriving in the first quarter see 2.3–4.6x the future reuse of the last quarter; arrival order alone predicts reuse at AUC 0.55–0.58; the leaky design's training labels had 34.3% / 46.3% of their mass after the cut | `python3 scripts/run_arrival_diagnostics.py` | `experiments/arrival_diagnostics.json` |
| **Cost-weight sensitivity**: unreachable share 79.3–97.1% under tenfold changes to λ_L and λ_B, one at a time | `python3 scripts/run_weight_sensitivity.py` | `experiments/weight_sensitivity.json` |
| **Belief controls**: a constant score must not beat a learned one (it did, until `quantile_match` was given mid-rank tie handling) | `python3 scripts/run_belief_controls.py` | `experiments/belief_controls.json` |
| **Capacity ladder, repaired metric** (supersedes `capacity_ladder.json`: all three placement routines now break ties by tier speed, not enum order) | `python3 scripts/run_capacity_ladder.py --out experiments/capacity_ladder_fixed.json` (an earlier revision of this row gave a `--fixed` flag the script has never had) | `experiments/capacity_ladder_fixed.json` |
| **Length attribution** (separates train length from eval length; AUC rises 38 points with the model held fixed) | `python3 scripts/train_session_features.py --train-requests N --requests M --out experiments/mooncake_attribution_sweep.json` (one row per run) | `experiments/mooncake_attribution_sweep.json` |
| **Censoring sweep**: 83–88% of LRB's training rows are right-censored at the default window, 88–91% at a shorter one, across 12 configurations on both traces. (The earlier row claimed "LRB spans 55–66% of Belady across its grid" from the **broken** implementation; the repaired grid spans 41.9–86.4%, so no point estimate there is citable and the claim is retired. That artifact is kept at `experiments/superseded/lrb_sweep.json`.) | `python3 scripts/run_lrb_sweep.py` (~2.5 h) | `experiments/lrb_sweep.json` |
| **LRB retraction, regenerated from code**: the retracted column (`tail_truncation`) and both repairs at all eight operating points; reproduces the stored table in all 32 cells (§AO.3) | `python3 scripts/run_lrb_retraction.py` | `experiments/lrb_retraction.json` |
| **Historical; withdrawn as an interpretation (§AZ)** — **Reachable ceiling, one frame, split-swept, with the synthetic control**: 84.4% / 87.6% unreachable at the midpoint (75.0–95.7% / 77.4–96.6% across splits) on production; 54.6% (29.4–77.9%) on the synthetic control | `python3 scripts/run_reachable_ceiling.py` | `experiments/reachable_ceiling.json` |
| **Reachable share by trace length** (§V-B, §AS): long-horizon effect | `python3 scripts/run_reachable_by_length.py` | `experiments/reachable_by_length.json` |
| **Historical; the ratios to the ceiling are withdrawn (§AZ)** — **External replication** (§V-C, §AT, §AU): Alibaba's four Bailian traces (16-token blocks, corrected bill): split protocol leaves 80.6–97.7% unreachable at the midpoint; the hazard arm reaches 1.5–15.2× the split ceiling with all actions, 1.9–3.9× on three traces and 0 on thinking with tier-only actions | `make reproduce-external` (downloads several GB) | `experiments/bailian_reachable_birthx.json`, `bailian_hazard_birthx.json` |
| **Split-instant sensitivity** (not cited by the paper; kept as a robustness record): linear ≈ GBDT to within 0.4 pts at all 10 configurations; captured in [+0.4%, +6.0%] of the full gap; oracle gap 70–87%. (Regenerated 2026-10-16. The earlier artifact gave 81–92% because it predated the 512-token block-size fix, not because of the belief scale; it was missing from `DEPENDS_ON`, so the staleness guard never saw it.) | `python3 scripts/run_split_sensitivity.py` | `experiments/split_sensitivity.json` |
| **Reactive tiering on the agentic source** (§V-F): working-set threshold (35% of Belady at a 1% tier → 99% at 10%) and the eviction-signal inversion (LRU 0.83–0.96 of Belady at 5%, LFU 0.29–0.31) | `python3 scripts/run_reactive_kvct.py` | `experiments/reactive_kvct_sweep.json` |
| **Sampling study** (Table 3, §V-E; Table 2's agentic headroom 68–73%): four randomized draws at 20 and 40 conversations; observed captured ranges [−858, +78] and [−166, +66] (tier-speed tie-break restored, 2026-10-20) | `python3 scripts/run_sampling_study.py --sizes 20,40 --draws 4` | `experiments/sampling_study.json` |
| *(PVLDB version only)* LoCoMo: retrieval dominates placement | `python3 scripts/run_locomo_baselines.py` (needs `OPENAI_API_KEY`) | `experiments/eval_locomo_leakfree.json` |
| **Capacity ladder** (superseded by `capacity_ladder_fixed.json` — kept for the diff): linear / GBDT / MLP agree on placement to within 0.4 pts despite a 29-pt AUC spread | `python3 scripts/run_capacity_ladder.py` | `experiments/capacity_ladder.json` |
| **Cost model derived from hardware, swept over 3 attention shapes × 5 device classes: headroom 54.9–97.8%, hand-written table 91.8%, 6/15 hierarchies non-monotonic** | `python3 scripts/run_calibration_sensitivity.py` | `experiments/calibration_sensitivity.json` |
| LeCaR + CACHEUS on both full traces | `python3 scripts/run_reactive_real.py --lrb` | `experiments/reactive_real_full_lrb.json` |
| *(PVLDB version only)* **LoCoMo at adequate scale**: 10 dialogues, 300 questions/arm, paired McNemar + per-dialogue sign test | `python3 scripts/run_locomo_powered.py --judge` (needs `OPENAI_API_KEY`, ~2.5 h) | `experiments/eval_locomo_powered.json` |
| *(PVLDB version only)* **Representation axis measured** (plaintext / summary / extract at equal token budget) | `python3 scripts/run_representation_axis.py --judge` | `experiments/representation_axis.json` |
| *(PVLDB version only)* LoCoMo null reported with its power: 0/18 comparisons survive Bonferroni; 246–710 questions/arm at alpha=0.05, but the paper judges at the Bonferroni-corrected threshold, where the three budgets need **758 / 1078 / 2589** — an earlier revision quoted "486–667", which dropped the third budget and sized against the uncorrected alpha (§S) | `python3 scripts/run_locomo_power.py` (no LLM calls) | `experiments/locomo_power.json` |
| Cost-model sensitivity, uniform-multiplier (superseded — it varies scale, not ratios) | `python3 scripts/run_sensitivity.py` | `experiments/sensitivity.json` |
| Figures | `python3 scripts/make_figures.py` | `paper/figs/*.pdf` |
| **Every number above, checked against its artifact** | `python3 scripts/check_paper_numbers.py` (exits non-zero on drift) | — |
| **Every artifact, checked against the code that produced it** — an artifact older than its source modules fails the run | same script, `DEPENDS_ON` (this is the guard whose absence let two false claims into a draft) | — |

## 5. What is calibrated, and what is not

`docs/claims_dependency.md` classifies every claim:

- **§A cost-model independent** — reuse distributions, AUCs, hit rates. These are properties of the
  traces and would not move if the cost tables changed. The paper's conclusions rest here.
- **§B cost-model dependent** — anything expressed as weighted placement cost, including "headroom".
  The paper's placement results use a declared latency table and are rerun under per-block costs
  measured in vLLM + LMCache on one A100 host (§BE, `run_measured_table.py`). That is a tier probe, not a
  replay of the policies in the serving stack: the replays are an additive per-block cost model.
- **§C not exercised** — the representation and timing axes. The traces record KV-block accesses only.
- **§D/§E/§F/§G** — invalidated, corrected, re-measured at full scale, and the sensitivity sweep.
  All kept deliberately, each with the defect or the change described.

## 6. Controls wired into the harness

The paper's §V-G catalogues **twenty-seven defects** that produced plausible-but-wrong numbers; `docs/claims_dependency.md`
catalogues each with the symptom it presented. The checks that catch them live in the code and the tests,
not just in prose:

| Control | Where |
|---|---|
| Demand estimated only from held-out history questions | `memqa.split_history`, `MemQATask.leak_free`, `tests/test_leakage.py` |
| Policy features restricted to the observable prefix | `traces.prefix_stats` / `future_counts` (docstring states the rule) |
| Oracle must rank by the future, not inherit the heuristic's order | `sequential._prepare(order_by="future")` |
| Splits taken over time, never over access-event indices | `Workload.time_split` |
| One split instant shared by features and costs | `kvct.load_kvct_with_meta`, `place_with_beliefs_at` in `scripts/train_kvct_placement.py`; `causal.split_by_arrival` |
| Ranking metric handles ties by mid-rank | `scripts/train_session_features.py::auc` |
| A no-learning baseline of the same form as the learned one | `sequential.prefix_greedy_cost` |
| **(missing — the gap that cost us)** sweep every parameter fixed for convenience | not wired in; trace length, pool size, and tier size each produced a reversed claim |
| Optimized simulator pinned to the reference implementation | `eval/online.simulate_fast`, `tests/test_online_fast.py` (96/96 exact match) |
| Eviction tie rules stated explicitly (LFU, then LRU) | `eval/online._victim` / `key_of` — an implicit rule made two correct implementations disagree |
| Placement tie rules identical in **all three** routines (numerator and denominator) | `sequential.place_with_beliefs` / `prefix_greedy_cost` / `_oracle_cost` — fixing one of three let a ratio be built from two different rules; its only symptom was two artifacts disagreeing (§W) |
| A constant belief must not outrank a learned one | `sequential.quantile_match` mid-rank ties, `run_belief_controls.py` — this control caught its own harness |
| A learner whose labels have no variance must fail loudly, not silently randomize | `lrb.py` raises on zero label variance (§V) |
| Artifacts must not outlive the code that produced them | `check_paper_numbers.py::DEPENDS_ON`, plus a guard asserting every artifact read is declared there. `experiments/.provenance.json` records the SHA-256 of every `src/stoa` module an artifact declares **and of its producer script and every script that one imports** (`verify.producer_scripts`); a recorded digest is compared whatever the timestamps say (§BJ: before, a module edited but left older than its artifact passed). Not tracked: input artifacts a producer reads, command-line arguments, and the data files beyond their checksums |
| A third-party sample must come from a fixed population | `data/kvct_SHA256SUMS` pins the 200 kv-cache-tester files (upstream commit 94f6046); `stoa.kvct` draws only from that list and raises on a missing or altered file; each sampling draw records its file names (§BJ) |
| Figure coverage is derived from `\includegraphics`, not maintained beside it | `stoa.verify.figure_coverage_gaps` — four of five freshness rules had aimed at figures the paper does not contain, and rules aimed at nothing never fire (§AM) |
| **Figures** must not outlive the artifacts they plot | `stoa.verify.stale_figures` — the paper embeds the PDF, not the JSON, so corrected text can ship beside an uncorrected plot (§AD) |
| The built PDF must not outlive its sources | `stoa.verify.stale_paper_pdf` — a correction in the `.tex` is not a correction until the PDF a reviewer reads is rebuilt |
| Released prose must carry the current numbers | `stoa.verify.prose_drift` — twice a correction landed in the `.tex` and not in the markdown (§AE) |
| A record may keep superseded values, but must mark them | `stoa.verify.unmarked_superseded` — the notebook stated a falsified conclusion 150 lines above its own retraction of it (§AF) |
| Retracted values must not appear outside a retracting paragraph | `stoa.verify.unmarked_superseded(scope="paragraph")` — the 68 numeric checks are *presence* tests; with 90% and 53% injected into the abstract every one still passed (§AH) |
| **Every guard above is itself tested**, in both directions | `tests/test_verify.py`, 73 tests, mutation-checked — four guards had lived in a script with no tests, where a refactor could delete one silently (§AG) |

`pytest -q` runs all **333** tests, including the leakage guards and the fast/reference equivalence
check, in about 2 min 45 s.

## 7. Known limitations

- The cost model is additive per block: no overlap, queueing or batching. Per-block costs were measured
  on one A100 host (tier probe, §BE); inside vLLM only store admission (§BM) and static-vs-recency host
  tiers (§BR) were replayed, not the multi-tier move policies; the remote RDMA tier
  was not measured (its price is swept, §BJ), and the replay has no discard-and-recompute action. The hardware-derived
  sweep (`run_calibration_sensitivity.py`) puts headroom at 54.9–97.8%, and the cost-weight sweep
  (`run_weight_sensitivity.py`) keeps the unreachable share at 79.3–97.1%.
- kv-cache-tester reactive results now sweep tier size over 20 and 40 pooled conversations (up to 7.9M
  accesses), made affordable by the heap-based simulator.
- Two trace sources, both KV-block level. No workload here exercises representation or timing choice.
- LLM-backed LoCoMo results depend on a third-party API and a substring/LLM-judge metric, not the
  benchmark's official scorer. The main result now rests on 300 questions/arm across 10 dialogues with
  paired tests (`eval_locomo_powered.json`); the **representation** probe still rests on 100/cell and is
  underpowered against the 129–718 its own power analysis demands — direction only, not a measurement.
- kv-cache-tester sampling defaults to a sorted prefix (`kvct._iter_conversations`), so repeated "samples"
  are nested. `run_sampling_study.py` draws randomized subsets (`seed=`) and is what the paper cites.

## 8. For the Reproducibility Committee: start here

The claim table above is complete but not ordered by cost. These four commands are that ordering,
cheapest first. The first needs no data, no network and no credentials.

```bash
make verify           # ~4 min   333 tests + every paper number against its artifact
make data-check       # instant  are the traces present and the right length?
make reproduce-fast   # ~2.5 h   the central claims, regenerated from the Mooncake traces (154 min from a clean clone)
make reproduce-full   # ~6 h     the above plus the LRB hyperparameter sweep
make reproduce-llm    # ~3 h     the two LoCoMo claims — needs OPENAI_API_KEY, costs about $5
```

`make verify` exits non-zero on any drift. It also checks things a number-checker usually does not:
that no artifact is older than the code that produced it, that no figure is older than the data it
plots, that the built PDF is not older than its sources, that released prose carries the current
numbers, that no retracted value appears outside a retracting paragraph, and that every emphasised
number in the paper is asserted against an artifact somewhere. Each of those guards exists because
its absence let a wrong number into a draft; `docs/claims_dependency.md` names which.

**What cannot be reproduced for free, stated plainly rather than discovered halfway through a run:**
`reproduce-llm` calls a hosted model. Two results depend on it (in the PVLDB version: §5.6 placement-vs-retrieval, §5.7 the
representation pilot). They cannot be bit-reproduced even with a key — `temperature=0` pins sampling,
not the served weights. The shipped artifacts hold aggregate results only (no prompts or response ids), and
the paper does not cite them: `check_paper_numbers.py` skips them as not in this paper.

Everything else runs on CPU and is free, except the two raw GPU measurements of §1, whose results are
committed. `pyproject.toml` keeps loose bounds so the package stays
installable; `requirements-lock.txt` is the provenance record of the exact versions every number
came from.
