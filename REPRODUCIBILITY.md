# Reproducibility package

Every number in the paper is produced by a script in this repository from public data. This file maps
each claim to the command that regenerates it, states what is and is not calibrated, and lists the
controls that are wired into the harness.

PVLDB's Experiment, Analysis & Benchmark category requires authors "to make available all experimental
data and related software (there are no excuses)"; the artifacts below are that package.

> **This package accompanies the PVLDB Volume 20 submission (Experiment, Analysis & Benchmark).** Every
> result in that paper except the GPU timings and serving replays regenerates on CPU from public data,
> with no API key; the raw GPU runs are committed and their summaries are re-derived on CPU. The
> LLM-dependent rows below (LoCoMo, the representation pilot) back the earlier PVLDB version, git tag
> `pvldb-final-2026-09`, and are **not in this paper**; they are kept for the record and marked. So are
> the rows marked "not cited by the current paper (kept for the notebook)".

Section references of the form §N or §N.M are to the current paper (§5 the matching rule, §6 the write
path, §7 the tie rule, §8 with the conventions fixed, §9 the defect summary, §10 limitations; §8.2 no longer prints its per-tier tables, so the 75–99% / 40–94% envelopes, the 3.5–7.3% ghost-hit share, the censoring shares and the LRB band in the rows below are in the artifacts only, and the checker lists those assertions as `[gone]`);
references with letters (§I, §T, §AZ, §BR, ...) are to sections of the lab notebook,
`docs/claims_dependency.md`.

## 1. Environment

CPU for everything except the hardware measurements. Every static placement, ladder, sweep and
additive-bill replay runs on CPU against a trace and the tiering simulator. Three kinds of raw
measurement need a CUDA host and are not bit-reproducible:

- the block-move timings on the A100 host (`measure_tier_costs.py`, §8.1, §AX);
- the vLLM + LMCache tier probe on the same host (`measure_serving_tiers.py`, §6.1, §BE);
- the serving replays on the RTX A6000 host (`scripts/serving_replay/`): store admission inside vLLM and
  SGLang's write rules (§6.2, §BM), and a static against a recency host tier inside vLLM (§8.1, §BR).

Their raw per-repetition and per-run numbers are committed (`experiments/tier_costs_a100.json`,
`serving_tiers_a100.json`, `write_contract_a6000.json`), and the summaries the paper uses are recomputed
from them on CPU. The GPU environment that produced the A100 measurements is in `requirements-gpu.txt`.

```bash
# poppler-utils (pdftotext, pdfinfo, pdffonts) for the checker: apt-get install poppler-utils
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # every package pinned, transitive ones included
pip install -e . --no-deps             # the package itself, without re-resolving the pins
pytest -q                    # 336 tests, ~3 min; torch-gated tests skip cleanly without torch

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

# kv-cache-tester agentic traces (~130 MB for 200 conversations). Not a source in the current paper, but
# run_source_stats.py (the section 4 workload statistics) loads both sources, so reproduce-full needs it.
python3 -c "from stoa.kvct import download; download(200)"

# LoCoMo (auto-downloads on first use; earlier PVLDB version only, not this paper)
python3 -c "from stoa.eval.locomo import load_locomo; load_locomo()"
```

The Alibaba Qwen traces (`make reproduce-external`, and the source of the serving replays) and PrefixSim's
two traces (`make reproduce-prefixsim`) are fetched by their own targets; `data/README.md` has each
source, its pin and its terms. `data/` is gitignored; nothing here is redistributed.

## 3. Retracted claims

**The paper counts four retracted claims** (§9): the three it calls "retracted claims" among its defect
table (the "+66–88% captured" headline, the decoupling result, and the LRB column that measured random
eviction) and the tie rule behind the split-time "ceiling" (§AZ). Two earlier retractions in the first
table below predate the paper's framing and are counted only here and in the notebook, and two further
sub-claims were falsified and later withdrawn. Each produced a plausible aggregate; none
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
falsified two claims of what was then §7.3 outright:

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
blocks without evidence moves a clairvoyant split-time reference by 48–63 points with a pooled fast tier;
while the live blocks fit in the fastest tier, knowing which seen blocks are dead is worth as much as
knowing their futures, and a seen-once rule captures 39.2% / 43.3% in a static bill
(`run_evidence_ladder.py`); online, a multi-tier LRU captures 84.5% / 87.7% with free moves, and at
measured move prices (0.75–1.87x one read plus one write) under five ledgers no replayed policy that moves
blocks beats the static frequency heuristic in an additive bill (`run_reactive_cost.py`,
`run_migration_ledger.py`, §AV–§AY).

## 3b. Environment, and what is hand-rolled

```bash
pip install -r requirements-lock.txt     # exact versions every paper number came from
```

`pyproject.toml` keeps loose lower bounds so the package stays installable; the lockfile is the
provenance record. The reference environment is Python 3.10 with torch 2.13.0+cpu, numpy 2.2.6,
httpx 0.28.1, pytest 9.1.1, matplotlib 3.10.9.

**scipy, scikit-learn and LightGBM are absent by design.** Fisher's exact test, exact McNemar and the
power simulations (`src/stoa/stats.py`), the gradient-boosted trees used by LRB and by the capacity
ladder (`src/stoa/gbdt.py`; the capacity ladder is not cited by the current paper), and every cache policy (ARC, LeCaR, CACHEUS, LRB) are reimplementations with **no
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
about **$3–5** and **$1** respectively; neither is in this paper. Everything else in this artifact is free,
and CPU-only except the raw GPU measurements of §1.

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
| **Workload statistics** (§4): on the two production Mooncake traces, 75.8 / 78.5% of blocks touched exactly once, a block read 1.6 / 2.2 times on average, 24 / 17 blocks per request. The artifact's agentic (kv-cache-tester) rows are not cited by the current paper (kept for the notebook) | `python3 scripts/run_source_stats.py` (the script loads both sources, so it needs the kv-cache-tester download) | `experiments/source_stats.json` |
| **Trace sizes** (§4): 12,031 (conversation) and 23,608 (toolagent) requests, from the artifact's full-trace rows. Its headroom by trace length is not cited by the current paper (kept for the notebook) | `python3 scripts/run_headroom_by_length.py` | `experiments/headroom_by_length.json` |
| **RETRACTED (§T, §U; one of §9's three "Retracted claims")** — the decoupling grid: ranking quality rose while the captured share stayed flat. The denominator was an unreachable oracle | `for n in 1500 6000 12031 23608; do python3 scripts/train_session_features.py --requests $n --out experiments/superseded/mooncake_session_rq2_full$n.json; done` (record only) | `experiments/mooncake_length_sweep.json`, `experiments/superseded/mooncake_session_rq2_full{12031,23608}.json` |
| **RETRACTED (one of §9's three "Retracted claims")** — kv-cache-tester think-time capture; the sign reverses with the number of conversations (+88% reversing to −48%, §9). The source is not cited elsewhere by the current paper | `python3 scripts/train_kvct_placement.py --convs 40 --out experiments/kvct_placement_fixed.json`, then the same with `--convs 70`, `100` and `150` writing `experiments/kvct_placement_n70.json`, `experiments/kvct_placement_n100.json` and `experiments/kvct_placement_n150.json` | `kvct_placement_n150.json` (−48%) vs `kvct_placement_fixed.json` (+88%) |
| **Reactive tiering on Mooncake, full traces** (§8.2): LRU, LFU or a fill-once cache alone reach 75–99% of Belady's hit rate on toolagent, 40–94% on conversation | `python3 scripts/run_reactive_real.py` (defaults to the full trace) | `experiments/reactive_real_full.json` |
| **ARC against the best pure rule** (§8.2) at the eight operating points; ARC receives an adaptation signal on 3.5–7.3% of misses | same run — `arc`, `arc_over_belady`, `arc_ghost_hit_rate_of_misses` columns | `experiments/reactive_real_full.json` |
| **RETRACTED (§V; one of §9's three "Retracted claims")** — the first LRB column: the training buffer was truncated to its tail, so labels were constant and eviction was random. Fixed (sliding window + uniform subsample, hard failure on zero label variance) and re-run; §8.2 reports the repaired LRB as a band and keeps only "LRB does not beat ARC" | `python3 scripts/run_reactive_real.py --lrb` (~35 min) | `experiments/reactive_real_full_lrb.json` |
| **Arrival-time conventions** (§7.4; §AP–§AS): order arms on one magnitude multiset and magnitude arms (constant mean, median), under both tie conventions. Ranking new blocks among themselves (by arrival order or at random; the artifact also holds a learned-score arm) moves the result by at most 5.3 points; moving them ahead of or behind equal-count visible blocks moves it by 14–29 points (both spans are taken over this artifact and the tier-only control in the next row). The artifact is the run without the tier-only restriction and also holds a split "ceiling"; the paper reports tier-only results, and the ceiling reading is withdrawn (§AZ) | `python3 scripts/run_arrival_admission.py` | `experiments/arrival_admission.json` |
| **Tier-only control** (§4, §7.2, §7.4; §AR): the same reference and arms with placement restricted to the tier. The hindsight oracle saves 45.8% and 28.6% of the frequency heuristic's post-split cost (§4); the split-time reference with dead blocks first reaches 20.4 / 15.3% (§7.2), read earlier as a ceiling (withdrawn, §AZ). `run_online_admission.py` reads this artifact | `python3 scripts/run_tier_only.py` | `experiments/tier_only.json` |
| **Estimated prior for new blocks** (§7.4, §AS): a new block's expected reuse against a seen-once block's, from a pseudo-split halfway through the prefix (0.52 against 0.30 on conversation), so new blocks are placed between count 2 and count 3. Tier-only it captures 47.0% / 51.7%, and nothing on the synthetic control; rescaling for its half-prefix counts moves it by at most 0.6 points (§10). The runs without `--tier-only` are loaded by the checker but not cited by the current paper | `python3 scripts/run_hazard_prior.py [--tier-only] [--rescale-cstar]` | `experiments/hazard_prior.json`, `hazard_prior_tier.json`, `hazard_prior_rescaled.json`, `hazard_prior_tier_rescaled.json` |
| **Online admission replay** (§8.1; §AT H6, §AV): the arrival-time policies replayed request by request from the heuristic's starting state, tier-only, with free and read+write-priced moves. Free moves: up to 57.3%; read+write: no arm beats the static heuristic; the estimated prior keeps 70% of its static gain only if a move costs at most 7.3% / 7.2% of the read+write price | `python3 scripts/run_online_admission.py` (reads `experiments/tier_only.json`) | `experiments/online_admission.json` |
| **Recency on the same bill** (§8.1, §AV): replay with no moves (asserted equal to the heuristic), multi-tier LRU, and cache-on-second-hit. LRU 84.5 / 87.7% free, −400.5 / −401.4% at one read plus one write per move; second-hit −6.2 / −2.8% free | `python3 scripts/run_reactive_cost.py` | `experiments/reactive_cost.json` |
| **Measured move price** (§8.1, §AX): block moves timed on one A100 80GB PCIe Gen4 x16 host, six runs, 64 MiB block (8B-class model, 512 tokens). GPU↔host moves cost 0.75–1.87× the read+write price the replay assumes, whether a move blocks serving or overlaps it (the two copy directions did not overlap on this host); demotion to its rotational disk 0.90–1.46×; every measured price is at least 10 times the estimated prior's 70% threshold. Remote RDMA not measured | raw timings: `python3 scripts/measure_tier_costs.py --dir <disk-tier dir> --out run.json` on a CUDA host (hardware-specific; not bit-reproducible); analysis: `python3 scripts/run_measured_migration.py [--collect run*.json]` (no GPU) | `experiments/tier_costs_a100.json` (raw), `measured_migration.json` |
| **Move ledgers** (§8.1, §AY): the online policies billed under the five ways a hierarchy charges a move (one read plus one write; the promotion's read credited to the serving access; clean lower copies kept; every block written through to host memory at creation; free). Under the priced ledgers LRU stays at −401.4 to −353.2% on production; no policy pays there once a move costs more than 0.28 of the read+write price (measured 0.75–1.87); only on the synthetic control does cache-on-second-hit turn positive (2.6 / 4.5%) under the two copy-keeping ledgers | `python3 scripts/run_migration_ledger.py` (~1 min) | `experiments/migration_ledger.json` |
| **Blocks without evidence** (§7.1–§7.3; §AZ, §BA): the dead share of visible blocks, the clairvoyant split-time reference under both tie rules, and what the oracle knows in parts (seen-once rule, which visible blocks are dead, visible futures), splits 0.3–0.7. 92.8 / 95.0% dead at the midpoint (88.8–96.0% across splits); reference 20.4 / 15.3% (dead first) vs 77.8 / 76.2% (dead last), a swing of 48–63 points across splits; seen-once rule 39.2 / 43.3% (25.6–52.3% across splits); the live visible blocks carry 45.7% / 74.5% of the billable post-split reuse; on 200 random ten-block workloads an exhaustive search beats the dead-first reference in 90 and the dead-last one in 83. The paper reports the tier-only rows; the ladder artifact also holds rows without that restriction, not cited by the current paper | `python3 scripts/run_evidence_ladder.py` (~1.5 h); `run_ceiling_ties.py` (~15 min, incl. the exhaustive toy check); `run_reuse_split.py` | `experiments/evidence_ladder.json`, `ceiling_ties.json`, `reuse_split.json` |
| **Blocks without evidence, external** (§7.3, §BA): the same parts on Alibaba's four Qwen traces, split 0.5, tier-only: 87.5–95.8% of visible blocks dead, reference 2.3–18.3% (dead first) vs 53.7–76.5% (dead last), seen-once rule 25.8–34.2% | `python3 scripts/run_evidence_ladder.py --bailian` (data per `data/README.md`) | `experiments/evidence_ladder_bailian.json` |
| **Prefix validity of per-block billing** (§3, Convention 2; §BD): hash-chain check (each block id fixes its predecessor, without exception among 288,500 and 409,616 block positions) and per-block vs prefix-usable hit rates for LRU and Belady; no hit whose prefix missed | `python3 scripts/run_prefix_validity.py` (~2 min) | `experiments/prefix_validity.json` |
| **What a serving stack measures** (§6.1, §BE): time to first token by where the prefix is held in vLLM 0.11 + LMCache 0.3.9 (8B-class model, the A100 host, rotational RAID disk read cold), and per-block costs; host load 2.56 ms, store 2.94 ms, recompute 41.0 ms, cold-disk load 45.4 ms per 512-token block | raw runs: `measure_serving_tiers.py --mode {none,cpu,disk} [--disk-cold]` on a CUDA host (hardware-specific); summary: `python3 scripts/run_serving_tiers.py [--collect DIR]` | `experiments/serving_tiers_a100.json` |
| **Results under the measured costs** (§6.1, §BE): the references, the seen-once rule and online LRU rerun with the serving costs in place of the declared latency table, the unmeasured remote tier swept; conclusions unchanged (reference 13.8–21.9% dead first vs 69.1–89.7% dead last; seen-once rule 31.8–58.9%; LRU breaks even only below 0.13–0.29 of the read+write price) | `python3 scripts/run_measured_table.py` (~3 min) | `experiments/measured_table.json` |
| **Why: departure from the independent reference model** (§7.5; §BF, §BJ; twenty shuffle seeds and chunk shuffles of 100/1,000/3,000 requests; the window sweep also at fixed byte capacity): Robbins / Good–Turing predictions against actual reuse with a shuffled-order control; the dead share and the references against the evaluation window; age-based rules (the registered rule captures less than the seen-once rule) | `python3 scripts/run_irm_departure.py [--bailian]`, `run_horizon.py`, `run_age_rules.py [--bailian]` | `experiments/irm_departure*.json`, `eval_window.json`, `age_rules*.json` |
| **Ski rental** (§8.1, §BG): rent-or-buy promotion across a price grid; it breaks even at 0.27 / 0.30 of the read+write price and loses 40.7–97.2% at every price in the measured band; counting the demotions each promotion forces cuts the loss to 4.1–16.8% | `python3 scripts/run_ski_rental.py` (~1 min) | `experiments/ski_rental.json` |
| **Reservation and sessions** (§7.2, §7.5; §BH): parking every visible block below the new blocks' mean future closes 52.4% of the gap between the dead-last reference and the exhaustive search on the small workloads and equals the dead-last reference on production (§7.2); measuring age by the session instead of the block changes the result by less than a point (§7.5) | `python3 scripts/run_reservation.py` (~7 min), `run_session_age.py` (~1 min) | `experiments/reservation.json`, `session_age.json` |
| **Tie rule across capacities** (§7.2 and its figure; §BI, §BJ): the three bounded tiers scaled together from a twentieth to one and a half times their sizes, with the dead-known reference and the seen-once rule; the tie rule moves the reference by 1–72 points on production (0–40 on the synthetic control), 49.5 / 53.7 points at two fifths and 1.2 / 5.2 at a twentieth, about one 80 GB GPU's worth of KV, where knowing deadness falls 8.6 / 5.1 points short of knowing every visible future; the oracle's advantage is 32.6 / 16.2 ms of block reads per post-split request under the declared latencies | `python3 scripts/run_ties_by_capacity.py` (~2 min) | `experiments/ties_by_capacity.json` |
| **One ledger for static and online; prices by path** (§8.1, and §7.3 for the seen-once rule; §BJ): every policy billed for storing each new block from the GPU and every static policy for its split-time rearrangement, prices split into GPU↔host (measured) and remote/disk (unmeasured). In the measured band LRU loses 46–333% on production, realizing the seen-once rule 37–160%; with GPU↔host at 0.75 LRU pays only if remote moves cost under 0.02–0.23 of read+write | `python3 scripts/run_physical_ledger.py` (~2 min) | `experiments/physical_ledger.json` |
| **LRB seeds** (§8.2, §BJ): both repairs, ten seeds, 2% tier; the registered "no seed reaches ARC" fails there (one or two of ten seeds reach ARC in three of four trace–repair pairs) | `python3 scripts/run_lrb_seeds.py` (~40 min, 36 workers) | `experiments/lrb_seeds.json` |
| **A published evaluator's matching rule** (§5, §BK): PrefixSim (the open simulator of arXiv 2609.28870) at commit 160d5f8 with `scripts/patches/prefixsim_first_miss.patch`, which adds hits counted up to a request's first miss (vLLM / SGLang matching) beside its own count; both its public traces at dataset revision ba89a34. RandomCompute's lead over LRU at 16k blocks on freeinference: +10.4 → −19.6 points; the patch agrees with PrefixSim's own hole dump to 1e-5 (freeinference, 16k blocks) | `make reproduce-prefixsim` (build + ~0.3 GB download + ~3 h on 8 jobs; toolchain in the script's docstring); `collect` alone rebuilds the artifact from a run directory | `experiments/prefixsim_matching.json` |
| **An independent implementation of the reaction policies** (§8.2, §BL): libCacheSim's LRU, LFU, ARC, LeCaR, CACHEUS, S3-FIFO, SIEVE, W-TinyLFU and Belady on our two Mooncake traces at our four tier sizes, inside PrefixSim, both hit counts. LRU/ARC/SIEVE agree with ours within 0.6 points of Belady; its LFU forgets counts on eviction (ours keeps them) and scores up to 14.7 lower, which changes two §8.2 comparisons at the 2% tier only | `python3 scripts/run_prefixsim_audit.py mooncake DIR` after `setup` (seconds) | `experiments/prefixsim_mooncake.json` |
| **The tie rule in a published evaluator outside KV caching** (§7.2, §BP): Cori (IPDPS'21) at GTkernel/cori-sim@ca2ef92, unmodified, under Python 2.7 / numpy 1.16.5, on its nine bundled traces; only the order among pages with equal binned counts changes (published unstable argsort, first-touch first, last first, five random). The cut falls inside a tie in 1,885 of 1,970 over-capacity periods; slowdowns move by up to 55.0 points; the best period moves on 6 of 9 traces; the best period's runtime by up to 6.4% (the paper's headline gap is 3%) | `make reproduce-cori` (clone + ~1 h on 48 cores; a Python 2.7 with numpy); `run_cori_tie_audit.py` alone re-derives the summary | `experiments/cori_ties.json` |
| **Store admission inside a serving stack** (§6.2, §BM): a 1,200-request slice of Alibaba traceA (400 warm-up) and a 600-request slice (200) replayed open-loop into vLLM 0.11 + DeepSeek-R1-Distill-Llama-8B on one RTX A6000 (PCIe Gen3), fresh server per run, host tier 40 or 120 GB, through LMCache 0.3.9 (store blocks the step) or vLLM's OffloadingConnector (asynchronous), with store-all / clairvoyant oracle / store-none sent per request; registered predictions held: the blocking path's oracle gain exceeds the store time it removes and grows with load, the asynchronous path's is under 5% where both rules reach the same host hit ratio (120 GB). Per-block prices on that GPU from `measure_serving_tiers.py`: store 8.3, load 5.5, recompute 73.1 ms. A second engine, SGLang 0.5.10.post1 HiCache with the same GPU pool: its three write policies; three of four registered predictions failed because `write_through_selective` counts a request's own completion as a second access; storing at completion rather than at creation lowers mean TTFT by 8.8% (median 17–23%; three runs) at 120 GB / 0.35x with equal hits | raw runs: `scripts/serving_replay/make_workload.py` (workloads from `data/bailian_qwen_traceA_blksz_16.jsonl`; digests in the artifact), then `STOA_ENV=… STOA_HF=… [SGL_ENV=… CUDA_HOME=…] scripts/serving_replay/matrix.sh {1,2,sgl,rep} DIR` on a CUDA host (~13 h); summary: `python3 scripts/run_write_contract.py [--collect DIR]` | `experiments/write_contract_a6000.json` |
| **Blocking toggled within one connector** (§6.2 "Blocking alone", §BW): vLLM's OffloadingConnector, the same connector with a serial blocking save (`serving_replay/blockstore_connector.py`), and LMCache 0.3.9, each with store-all and store-none, on the 1,200-request traceA slice with a 40 GB host tier, on one A100 80 GB with the GPU tier held at 4,562 blocks and rates multiplied by k = 1.3 (calibration rule and readings fixed before the runs); 85 runs in ten shuffled blocks, none excluded. Storing everything changes the median time to first token by −3.2% (stock), +52.2% (blocking) and +31.4% (LMCache); a load sweep at six rates is reported per millisecond stored | the traceA slice as in the row above, then `G=<gpu> ./campaign5_a100.sh` (from `scripts/serving_replay/campaigns/`) in a directory that holds the harness files, the environment as `env/` and the model cache as `hf/`, on a CUDA host (~34 h); summary: `python3 scripts/run_blocking_toggle.py [--collect DIR]` | `experiments/blocking_toggle_a100.json` |
| **A static against a recency host tier inside vLLM** (§8.1, §BR): vLLM's asynchronous offloading connector with its stock recency host tier ("lru") against static host tiers that admit planned blocks and never evict ("static", the frequency heuristic; "prior", the estimated prior), traceA at 0.35x on the RTX A6000, GPU cache LRU, a 40 GB and a 120 GB host tier (admission to one tier, not the multi-tier moves of the free ledger); 24 runs, four interleaved blocks of {lru, static, prior} per tier size; registered. At 40 GB the static frequency heuristic is 19.5% faster in median time to first token (18.4–20.8% in every block), holding 2.4 times the host hits (7.1% of tokens against 2.9%); at 120 GB the two are within 1.3%. Against recency the estimated prior is 2.0% faster at 40 GB and 6.0% slower at 120 GB | raw runs, on a CUDA host: section 4a below; summary, no GPU: `python3 scripts/run_write_contract.py [--collect DIR]` | `experiments/write_contract_a6000.json` (`summary.moving_vs_static`) |
| **Modern baselines** (§8.2, §BB): S3-FIFO, SIEVE, W-TinyLFU beside Belady, LRU and ARC at the four tier sizes; never above the best plain rule | `python3 scripts/run_modern_baselines.py` (~1 min) | `experiments/modern_baselines.json` |
| **Seeds and baseline fairness** (§8.2, §BS): LeCaR/CACHEUS over ten seeds, LFU with a bounded ghost list, W-TinyLFU with a 4-bit Count-Min sketch | `python3 scripts/run_baseline_fairness.py` (~3 min) | `experiments/baseline_fairness.json` |
| **Exposure confound** — not cited by the current paper (kept for the notebook, §AP): how much more future reuse early arrivals see, and what the leaky design's training labels counted after the cut | `python3 scripts/run_arrival_diagnostics.py` (in `make reproduce-full`) | `experiments/arrival_diagnostics.json` |
| **Cost-weight sensitivity** — no number cited by the current paper (kept for the notebook; §10 names the cost weights among the swept choices): tenfold changes to λ_L and λ_B, one at a time. Its reading as an "unreachable share" is withdrawn with the ceiling (§AZ) | `python3 scripts/run_weight_sensitivity.py` (in `make reproduce-full`) | `experiments/weight_sensitivity.json` |
| **Belief controls** — not cited by the current paper (kept for the notebook; the checker still loads the artifact): a constant score must not beat a learned one (it did, until `quantile_match` was given mid-rank tie handling) | `python3 scripts/run_belief_controls.py` | `experiments/belief_controls.json` |
| **Capacity ladder, repaired metric** — not cited by the current paper, which has no ranker ladder (kept for the notebook; the checker still loads the artifact). Supersedes `capacity_ladder.json`: all three placement routines now break ties by tier speed, not enum order | `python3 scripts/run_capacity_ladder.py --out experiments/capacity_ladder_fixed.json` (an earlier revision of this row gave a `--fixed` flag the script has never had) | `experiments/capacity_ladder_fixed.json` |
| **Length attribution** — not cited by the current paper (kept for the notebook): separates train length from eval length for the ranking metric with the model held fixed | `python3 scripts/train_session_features.py --train-requests N --requests M --out experiments/mooncake_attribution_sweep.json` (one row per run) | `experiments/mooncake_attribution_sweep.json` |
| **Censoring sweep** (§8.2): 83–88% of LRB's training rows are right-censored at the default window, 88–91% at a shorter one, across 12 configurations on both traces. (The earlier row claimed "LRB spans 55–66% of Belady across its grid" from the **broken** implementation; the repaired grid spans 41.9–86.4%, so no point estimate there is citable and the claim is retired. That artifact is kept at `experiments/superseded/lrb_sweep.json`.) | `python3 scripts/run_lrb_sweep.py` (~2.5 h) | `experiments/lrb_sweep.json` |
| **LRB band, regenerated from code** (§8.2): the retracted column (`tail_truncation`) and both repairs at all eight operating points; reproduces the stored table in all 32 cells (§AO.3) | `python3 scripts/run_lrb_retraction.py` | `experiments/lrb_retraction.json` |
| **Split-time "ceiling", split-swept, with the synthetic control** — not cited by the current paper (kept for the notebook); its reading as the share out of a split-time policy's reach is withdrawn (§AZ), and the paper calls no reference a ceiling. `run_tier_only.py` runs this script in-process for the tier-only reference | `python3 scripts/run_reachable_ceiling.py` (in `make reproduce-full`) | `experiments/reachable_ceiling.json` |
| **Reachable share by trace length** — not cited by the current paper (kept for the notebook, §AS) | `python3 scripts/run_reachable_by_length.py` (in `make reproduce-full`) | `experiments/reachable_by_length.json` |
| **Estimated prior, external** (§7.4; §AT, §AU): Alibaba's four Qwen Bailian traces (16-token blocks, creations unbilled), tier-only: the estimated prior captures 54.3%, 34.2% and 45.9% on three and 0.0% on the fourth (thinking). The split-protocol artifact `bailian_reachable_birthx.json` and every ratio to its "ceiling" are not cited by the current paper (withdrawn, §AZ; kept for the notebook) | `make reproduce-external` (downloads several GB) | `experiments/bailian_hazard_birthx.json`, `bailian_reachable_birthx.json` |
| **Split-instant sensitivity** — not cited by the current paper (kept for the notebook as a robustness record of the ranker comparison; regenerated 2026-10-16 after the 512-token block-size fix) | `python3 scripts/run_split_sensitivity.py` | `experiments/split_sensitivity.json` |
| **Reactive tiering on the agentic source** — not cited by the current paper (kept for the notebook; cut 2026-11-24, §BN): the working-set threshold and the eviction-signal inversion on kv-cache-tester | `python3 scripts/run_reactive_kvct.py` | `experiments/reactive_kvct_sweep.json` |
| **Sampling study** — not cited by the current paper (kept for the notebook; cut 2026-11-24, §BN): four randomized draws at 20 and 40 kv-cache-tester conversations, a negative result (tier-speed tie-break restored, 2026-10-20) | `python3 scripts/run_sampling_study.py --sizes 20,40 --draws 4` | `experiments/sampling_study.json` |
| *(PVLDB version only)* LoCoMo: retrieval dominates placement | `python3 scripts/run_locomo_baselines.py` (needs `OPENAI_API_KEY`) | `experiments/eval_locomo_leakfree.json` |
| **Capacity ladder** (superseded by `capacity_ladder_fixed.json`; not cited by the current paper, kept for the diff and the notebook): linear / GBDT / MLP rankers compared on placement | `python3 scripts/run_capacity_ladder.py` | `experiments/capacity_ladder.json` |
| **Latency ratios derived from hardware** (§10): latency tables derived from other attention shapes and device classes; 6 of the 15 configurations reorder the hierarchy in a way the fixed capacities cannot express, and the ladder and the online replays were not rerun under these tables. The sweep's headroom figures are not cited by the current paper | `python3 scripts/run_calibration_sensitivity.py` | `experiments/calibration_sensitivity.json` |
| **Adaptive designs against the best pure rule** (§8.2): ARC, LeCaR and CACHEUS on both full traces at the four tier sizes; the best adaptive or learned policy beats the best pure rule by at most 4.6 points of Belady | `python3 scripts/run_reactive_real.py --lrb` | `experiments/reactive_real_full_lrb.json` |
| *(PVLDB version only)* **LoCoMo at adequate scale**: 10 dialogues, 300 questions/arm, paired McNemar + per-dialogue sign test | `python3 scripts/run_locomo_powered.py --judge` (needs `OPENAI_API_KEY`, ~2.5 h) | `experiments/eval_locomo_powered.json` |
| *(PVLDB version only)* **Representation axis measured** (plaintext / summary / extract at equal token budget) | `python3 scripts/run_representation_axis.py --judge` | `experiments/representation_axis.json` |
| *(PVLDB version only)* LoCoMo null reported with its power: 0/18 comparisons survive Bonferroni; 246–710 questions/arm at alpha=0.05, but the paper judges at the Bonferroni-corrected threshold, where the three budgets need **758 / 1078 / 2589** — an earlier revision quoted "486–667", which dropped the third budget and sized against the uncorrected alpha (§S) | `python3 scripts/run_locomo_power.py` (no LLM calls) | `experiments/locomo_power.json` |
| Cost-model sensitivity, uniform-multiplier (superseded — it varies scale, not ratios; not cited by the current paper) | `python3 scripts/run_sensitivity.py` | `experiments/sensitivity.json` |
| Figures: the paper embeds four (`fig_conventions`, `fig_ties`, `fig_contract`, `fig_price`) | `python3 scripts/make_figures.py` | `paper/figs/*.pdf` |
| **Every number above, checked against its artifact** | `python3 scripts/check_paper_numbers.py` (exits non-zero on drift) | — |
| **Every artifact, checked against the code that produced it** — an artifact older than its source modules fails the run | same script, `DEPENDS_ON` (this is the guard whose absence let two false claims into a draft) | — |

### 4a. The in-vLLM static-against-recency replay (§8.1, notebook §BR)

The raw runs need a CUDA host with vLLM 0.11 and the model of §6.2 (the paper's ran on one RTX A6000);
re-deriving the summary from the committed runs does not.

```bash
# 1. Workload: the traceA slice of the store-admission replay (make_workload.py; digests are in the artifact).
# 2. Plans: the static and the prior placement for each host-tier size, from the same slice.
python3 scripts/serving_replay/plan_static.py data/bailian_qwen_traceA_blksz_16.jsonl plan_static_40.json \
    --start 10000 --n 600 --warmup 200 --host-gb 40  [--simulate]   # --simulate prints the host-hit shares
python3 scripts/serving_replay/plan_static.py data/bailian_qwen_traceA_blksz_16.jsonl plan_static_120.json \
    --start 10000 --n 600 --warmup 200 --host-gb 120
# 3. One run. `offstatic` selects scripts/serving_replay/staticstore_connector.py, whose host tier admits the
#    blocks STOA_PLAN lists for the policy (static or prior) and never evicts; `offload store-all` is the
#    stock connector, the recency tier ("lru").
STOA_ENV=… STOA_HF=… CPU_GB=40 STOA_PLAN=plan_static_40.json \
    scripts/serving_replay/run_one.sh offstatic static 0.35 traceA600.jsonl OUTDIR
# 4. The campaign: scripts/serving_replay/campaigns/campaign4_runs.txt lists the 24 runs (four interleaved
#    blocks of {lru, static, prior} per tier size), and campaign4.sh beside it is the launcher as run on the
#    shared host: it starts each run only after 10 quiet minutes. Its paths are host-specific; edit them.
# 5. Summary, no GPU. Without --collect it re-derives the summary from the runs committed in the artifact.
#    With --collect DIR it rebuilds the artifact from DIR, the directory of the store-admission runs (the
#    row above), expecting these runs in DIR/campaign4 beside runs.txt (a copy of the run list), the
#    launcher's load.txt and load_trace.txt, and the two plans, which it regenerates and compares.
python3 scripts/run_write_contract.py [--collect DIR]    # experiments/write_contract_a6000.json, summary.moving_vs_static
# Blocking toggled within one connector (§6.2 "Blocking alone", §BW): campaign 5 on one A100,
#    serving_replay/campaigns/campaign5_a100.sh with campaign5_a100_runs.txt (85 runs, ~34 h). --collect DIR
#    expects DIR/campaign5, DIR/calib_a100, DIR/calib_a6000, DIR/smoke and DIR/traceA1200.jsonl.
python3 scripts/run_blocking_toggle.py [--collect DIR]   # experiments/blocking_toggle_a100.json
```

## 5. What is calibrated, and what is not

`docs/claims_dependency.md` classifies every claim:

- **§A cost-model independent** — reuse distributions, AUCs, hit rates. These are properties of the
  traces and would not move if the cost tables changed. The paper's conclusions rest here.
- **§B cost-model dependent** — anything expressed as weighted placement cost, including the oracle's
  advantage. The paper's placement results use a declared latency table and are rerun under per-block
  costs measured in vLLM + LMCache on one A100 host (§BE, `run_measured_table.py`). That is a tier probe,
  and those replays are an additive per-block cost model, not measurements of latency under load. Inside
  a serving stack the paper replays only store admission and SGLang's write rules (§6.2, §BM) and a
  static against a recency host tier (§8.1, §BR; admission to one tier, not multi-tier moves), on one
  RTX A6000 and two traces.
- **§C not exercised** — the representation and timing axes. Every result in the paper uses tier-only
  actions (a KV block is moved, not re-encoded); the traces record KV-block accesses only.
- **§D/§E/§F/§G** — invalidated, corrected, re-measured at full scale, and the sensitivity sweep.
  All kept deliberately, each with the defect or the change described.

## 6. Controls wired into the harness

The paper's §9 summarizes **thirty-two defects** that produced plausible-but-wrong numbers; `docs/claims_dependency.md`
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
| Sweep the parameters once fixed for convenience (trace length, pool size and tier size each produced a reversed claim) | `scripts/run_split_sensitivity.py` (split instant), `scripts/run_ties_by_capacity.py` and `scripts/run_capacity_ladder.py` (tier size), the full-length Alibaba replays (trace length). There is no generic guard: a newly introduced parameter is swept only if someone adds it |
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

`pytest -q` runs all **336** tests, including the leakage guards and the fast/reference equivalence
check, in about 2 min 45 s.

## 7. Known limitations

- The cost model is additive per block: no overlap, queueing or batching. Per-block costs were measured
  on one A100 host (tier probe, §BE); inside vLLM only store admission (§BM) and static-vs-recency host
  tiers (§BR) were replayed, not the multi-tier move policies; the remote RDMA tier
  was not measured (its price is swept, §BJ), and the replay has no discard-and-recompute action. The
  results use a declared per-tier latency table and are rerun under the measured one; the ladder and the
  online replays were not rerun under tables derived from other attention shapes and device classes
  (`run_calibration_sensitivity.py`), 6 of the 15 of which reorder the hierarchy (§10).
- Every placement result is a single deterministic run with no confidence interval, though the split, trace
  length, evaluation window, tier capacities, cost weights, tie rule and billing are swept (§10).
- The sources (Mooncake, Alibaba's Qwen traces, PrefixSim's two traces) are all KV-block hash streams from
  transformer prefix caching: independent in provenance, not in mechanism. Every result is tier-only; no
  workload here exercises a representation or timing choice.
- Not in this paper (earlier PVLDB version only): the LLM-backed LoCoMo results depend on a third-party API
  and a substring/LLM-judge metric, not the benchmark's official scorer; the **representation** probe is
  underpowered against what its own power analysis demands — direction only, not a measurement.
- Not cited by the current paper (kept for the notebook): the kv-cache-tester results. Its sampling
  defaults to a sorted prefix (`kvct._iter_conversations`), so repeated "samples" are nested;
  `run_sampling_study.py` draws randomized subsets (`seed=`).

## 8. For the Reproducibility Committee: start here

The claim table above is complete but not ordered by cost. These four commands are that ordering,
cheapest first. The first needs no data, no network and no credentials.

```bash
make verify           # ~4 min   336 tests + every paper number against its artifact
make data-check       # instant  are the traces present and the right length?
make reproduce-fast   # about 2.5 h or less   the central claims, regenerated from the Mooncake traces (154 min from a
                      #          clean clone, before seven steps the paper does not cite moved to reproduce-full)
make reproduce-full   # ~6 h     the above plus the evidence ladder, the LRB runs and the uncited record
make reproduce-llm    # ~3 h     the two LoCoMo claims — needs OPENAI_API_KEY, costs about $5
```

Three further targets regenerate the external pieces: `make reproduce-external` (the Alibaba replication,
several GB), `make reproduce-prefixsim` (§5 and §8.2's independent implementation; ~3 h, a C++ toolchain) and
`make reproduce-cori` (§7.2's tie rule in Cori's simulator; ~1 h on 48 cores, a Python 2.7). The GPU
timings and serving replays need a CUDA host (§1, §4a).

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

Everything else runs on CPU and is free, except the raw GPU measurements of §1 (the A100 timings and
tier probe, the A6000 serving replays), whose results are committed. `pyproject.toml` keeps loose bounds so the package stays
installable; `requirements-lock.txt` is the provenance record of the exact versions every number
came from.
