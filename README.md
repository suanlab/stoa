# STOA — Storage & Tiered Orchestration for Agents

Reproducibility package for **"The Unseen Block: How Evaluation Conventions
Decide KV-Cache Results"** (prepared for PVLDB Volume 20 / VLDB 2027, Experiment, Analysis & Benchmark category).

The paper asks what an evaluation of KV-cache tiering has to fix, and measures three conventions that such
evaluations leave unstated and that each reverse a conclusion: the **tie rule** for blocks without evidence,
the **matching rule** that decides which cached blocks count as hits, and the **write path** that decides what
a store costs a request. The short version:

- **Most blocks a policy can see are dead.** On the two production Mooncake traces, **92.8% and 95.0%** of
  the blocks seen before the midpoint split are never read again (88.8–96.0% across splits); the few live
  ones fit in the fastest tier, and the rest of the reuse falls on blocks not yet created.
- **A tie rule was the headline.** A clairvoyant split-time reference gives dead seen blocks and unseen
  blocks the same belief, zero. Broken by item order (dead blocks first), as earlier versions of this
  paper did, it reaches 20.4% and 15.3% of a hindsight oracle's advantage (tier-only actions); with dead
  blocks parked behind new ones, **77.8% and 76.2%**. Neither is an upper bound (an exhaustive check on
  small workloads beats both), and the paper calls neither a ceiling. The earlier headline, that most of
  the advantage is out of a split-time policy's reach, and every ratio against that "ceiling" were this
  tie rule, retracted for a pooled fast tier (notebook §AZ; `run_ceiling_ties.py`). The swing needs a fast
  tier that is large beside the live blocks: it holds across splits at the pooled sizes and nearly
  vanishes at one GPU's worth of KV (`run_ties_by_capacity.py`).
- **Deadness, not ranking, is what placement has to get right.** While the live blocks fit in the fastest
  tier, knowing which seen blocks are dead is worth as much as knowing every seen block's future; a
  parameter-free rule that parks seen-once blocks behind new ones captures 39.2% / 43.3% in a static bill
  (nothing at one GPU's worth), and an estimated prior for new blocks 47.0% / 51.7%
  (`run_evidence_ladder.py`, `run_hazard_prior.py`; notebook §BA, §AS).
- **A published simulator's headline reverses under the engines' matching rule.** vLLM and SGLang stop
  matching a request at its first miss. PrefixSim counts a cached block as a hit even behind a block that
  missed; counted the way the engines match, its compute-aware policy goes from 10.4 points ahead of LRU
  to 19.6 points behind (`run_prefixsim_audit.py`, §BK).
- **Online, the price of a move decides.** A multi-tier LRU captures 84.5% / 87.7% when moves are free;
  timed on an A100 PCIe host a move costs 0.75–1.87x one read plus one write, and under five ways of
  billing a move none of the replayed policies that move blocks beats the static frequency heuristic while a
  move takes link time a load needs, as on that host, unless a move to the remote tier, which was not
  measured, costs less than about a quarter of a read plus a write; with free moves LRU wins
  (`run_reactive_cost.py`, `measure_tier_costs.py`, `run_migration_ledger.py`; §AV, §AX, §AY). Inside
  vLLM, whose asynchronous connector hides moves, a static host tier is still 19.5% faster than its
  recency tier at 40 GB, through hits, and within 1.3% at 120 GB (`serving_replay/plan_static.py`,
  `run_write_contract.py`; §BR).
- **Reaction stays near plain rules.** Rules that forecast nothing reach 75–99% of Belady on toolagent and
  40–94% on conversation; ARC, LeCaR and CACHEUS beat the best of them by at most 4.6 points when frequency
  remembers evicted blocks (8.5 at the tightest tier when it does not); LRB, S3-FIFO, SIEVE and W-TinyLFU
  do not beat it (`run_reactive_real.py`, `run_modern_baselines.py`, `run_prefixsim_audit.py`; §BB, §BL).
- **The write path decides whether admission matters.** Replayed into vLLM on one RTX A6000, storing every
  block changes median time to first token near saturation by −3.2% over storing none, within run-to-run
  spread, when the save is asynchronous (vLLM's offloading connector), and raises it by 52.2% when that
  connector is changed only to run each save after its step and wait for it; LMCache, which blocks, pays
  31.4% there and 72.4% on an RTX A6000 (`run_blocking_toggle.py`, §BW). Where
  admission leaves host hits unchanged, a clairvoyant admission rule is 31.1% faster through LMCache and
  within 0.3% through the asynchronous connector. The additive store price is wrong both ways. In SGLang, a write rule documented to
  store a block on its second access stores every request that decodes a second token, and storing at a request's completion rather than at
  its prefill lowers mean latency by 8.8% at the heavier load (median 17–23%) with the same hits (`run_write_contract.py`, `serving_replay/`, §BM).

A block's creation (its KV is computed) is a compulsory miss and is never billed; billing it as a cache
read, as earlier versions did, inflated the oracle's advantage about 3x (notebook §AS).

## Quick start

```bash
# poppler-utils (pdftotext, pdfinfo, pdffonts) is needed by the checker, which reads the built PDF:
#   apt-get install poppler-utils   |   brew install poppler
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt      # exact versions the paper's numbers came from, FIRST
pip install -e . --no-deps                # then the package itself, without re-resolving them

make verify                                # 336 tests (~3 min), then every paper number vs its artifact
```

To regenerate the central claims rather than check them, fetch the three Mooncake traces as
`data/README.md` describes (about 9 MB), then `make data-check && make reproduce-fast` (about 2.5 h or less,
CPU only; a clean clone reproduced every artifact byte for byte). `REPRODUCIBILITY.md` lists the other tiers.

`check_paper_numbers.py` re-derives each headline quantity from `experiments/*.json` and greps the
LaTeX source for it. It exits non-zero on drift, on a missing artifact, and on too few checks — a
checker that passes vacuously is worse than none.

Then fetch the data (`data/README.md`) and re-run whatever you want; `REPRODUCIBILITY.md` maps every
claim to a command and an artifact.

## Layout

| path | what |
|---|---|
| `src/stoa/` | the library: MDP interfaces, simulator, placement, cache policies, statistics |
| `scripts/` | one script per experiment, each writing a named artifact |
| `src/stoa/{rl,train,orchestrator,policy,llm}.py`, `src/stoa/eval/{benchmarks,budget,locomo,memqa,representation,retrieval}.py` | scaffolding for the MDP formulation and control-plane sketch that earlier versions carried (removed from the paper) and for the LLM results of the earlier PVLDB version; no number in this paper uses them |
| `experiments/` | the artifacts every number in the paper is checked against |
| `experiments/superseded/` | artifacts behind retracted claims, kept as record, read by nothing |
| `paper/` | LaTeX source (official PVLDB template; the ICDE version is `main_icde.tex`, an earlier PVLDB version `main_pvldb.tex`) |
| `docs/CONVENTIONS.md` | architecture, commands, and the conventions the codebase holds itself to |
| `docs/claims_dependency.md` | the lab notebook: every claim, what it depends on, and what was retracted |
| `tests/` | 336 tests, most of which pin a specific defect we hit |

## What is hand-rolled, and why it matters

scipy, scikit-learn and LightGBM are **absent by design, with no fallback path**. Fisher's exact test,
exact McNemar and the power simulations (`src/stoa/stats.py`), the gradient-boosted trees
(`src/stoa/gbdt.py`), and every cache policy (ARC, LeCaR, CACHEUS, LRB) are reimplementations. A
reproducer who has those libraries installed therefore gets identical numbers — nothing here silently
switches implementation based on what is present.

The cost is that our GBDT is not `HistGradientBoostingRegressor`, and we say so where it matters.

## Read this before trusting a number

The paper's §9 summarizes **thirty-two measurement defects whose only symptom was a plausible number**;
`docs/claims_dependency.md` records each one, with its fix and the guard that now catches it. The paper
counts **four retracted claims**: three in its "Retracted claims" row and the split-time "ceiling" (§AZ).
Two earlier retractions predate the paper's framing and are counted only here. Two of the retractions
were found by adversarial review *after* the error catalogue had been written. Two further sub-claims
were falsified by a re-verification pass, and later withdrawn with two more readings when an audit
found that the arrival-time experiment had leaked future information into its labels and belief
magnitudes (§AP), after every number check had passed; re-verifying that fix found its order controls
had differed in magnitude too, and two more readings went (§AQ). Every one produced a reasonable-looking
aggregate. None was caught by a check that did not compare a reported quantity
against what it was arithmetically able to be — or against the timestamp of the program that wrote it.

That document is not an apology; it is the part of this work most likely to transfer. If you take one
thing from this repository, take the habit of asking what a number's denominator could have been.

## Status

- The LRB column is reported as a **band, not a point**: two defensible repairs of the same bug differ
  by up to 2.1 points. With seed 0 LRB is below ARC at all eight operating points under both repairs; over
  ten seeds at the 2% tier one or two seeds reach ARC, so the claim the paper keeps is narrower: LRB does
  not beat ARC (§8.2).
- The estimated prior for new blocks fixes one pseudo-split and its count bins. It gains nothing on one of
  Alibaba's four traces and on the synthetic control, so the direction the prefix gives has to be checked
  per workload (§7.4, §10).
- Every result uses tier-only actions: a KV block is moved, not re-encoded (§3). The earlier formulation's
  representation and timing axes are not part of this paper.
- Per-block costs were measured in vLLM 0.11 + LMCache 0.3.9 on one A100 host (a tier probe, notebook
  §BE), and the results are rerun under them. Inside a serving stack, four store-admission rules and three
  host-tier placements (recency, static, estimated prior) were replayed in vLLM and three write rules in
  SGLang, on one RTX A6000 and two traces (§BM, §BR); the other placement and move results are an additive
  per-block bill, not statements about latency under load. The remote RDMA tier was not measured (its
  price is swept, §BJ).

## Licence

Code, experiment artifacts and documentation: **Apache-2.0** (see `LICENSE`). This matches the Mooncake
project whose traces we measure, and carries an explicit patent grant.

The paper text under `paper/` is the authors'. Third-party data is **not** redistributed — see
`data/README.md` for each source and its terms; we make no licence claim over any of it.
