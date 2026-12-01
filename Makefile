# Tiered reproduction for a reproducibility committee (PVLDB Vol. 20 EA&B: "there are no excuses").
#
# The claim->command->artifact table in REPRODUCIBILITY.md is complete but not ordered by cost:
# some rows take seconds, one takes 2.5 hours, and two need a paid API key. A committee member
# should not have to read twenty rows to find out which is which. These targets are that ordering.
#
#   make verify          ~3 min, no data, no network    -- does the shipped artifact hold together?
#   make reproduce-fast  ~2.5 h, Mooncake traces only   -- the central claims, from scratch (154 min, clean clone)
#   make reproduce-full  ~6 h,    + the LRB sweep       -- everything CPU-only
#   make reproduce-prefixsim ~3 h, + a C++ toolchain, ~0.3 GB -- a third-party simulator on its own traces
#   make reproduce-llm   ~3 h,    + OPENAI_API_KEY, ~$5 -- the two claims that cannot be free
#
# `verify` is the one to run first and the one that fails loudest. It needs Python and poppler-utils
# (pdftotext, pdfinfo, pdffonts: the checker reads the built PDF a reviewer reads; without them those
# checks report UNCHECKED and fail rather than pass).

PY ?= python3
SHELL := /bin/bash

.PHONY: reproduce-external reproduce-prefixsim reproduce-cori help verify reproduce-fast reproduce-full reproduce-llm figures paper clean data-check

help:
	@echo "make verify          — 333 tests + every paper number against its artifact (no data needed)"
	@echo "make data-check      — are the traces present and the right length?"
	@echo "make reproduce-fast  — regenerate the central claims from the Mooncake traces (~2.5 h, mostly single-threaded)"
	@echo "make reproduce-full  — the above plus the LRB hyperparameter sweep (~6 h)"
	@echo "make reproduce-cori     — Cori's page-scheduler simulator under eight tie orders (~1 h on 48 cores, Python 2.7)"
	@echo "make reproduce-prefixsim — PrefixSim on its own traces with first-miss scoring (~3 h, C++ toolchain)"
	@echo "make reproduce-llm   — the two LoCoMo claims; needs OPENAI_API_KEY, costs about \$$5"
	@echo "make figures paper   — redraw figures, rebuild the PDF"
	@echo ""
	@echo "Start with 'make verify'. It exits non-zero on any drift and needs no downloads."

# --- tier 0: does the shipped artifact hold together? --------------------------------------
verify:
	$(PY) -m pytest -q
	$(PY) scripts/check_paper_numbers.py
	@echo
	@echo "To also fetch the artifact URL with no credentials (what a reviewer sees):"
	@echo "  STOA_CHECK_URL=1 $(PY) scripts/check_paper_numbers.py"

# --- data ---------------------------------------------------------------------------------
data-check:
	@for f in data/mooncake_conversation_trace.jsonl data/mooncake_toolagent_trace.jsonl \
	          data/mooncake_synthetic_trace.jsonl; do \
	  if [ -f $$f ]; then printf "%8d lines  %s\n" "$$(wc -l < $$f)" "$$f"; \
	  else echo "MISSING $$f — see data/README.md"; fi; done
	@cd data && sha256sum -c --quiet SHA256SUMS && echo "SHA-256 matches the pinned Mooncake commit for all three traces."
	@echo "Expect 12031 (conversation), 23608 (toolagent) and 3993 (synthetic control). Several results run both traces to exhaustion, so a"
	@echo "truncated download changes the numbers silently."

# --- tier 1: the central claims, CPU only, no API key -------------------------------------
# run_capacity_ladder.py writes the SUPERSEDED capacity_ladder.json by default; the paper
# cites the repaired-metric run, so the output path is explicit. An earlier version of this
# target omitted it and regenerated the retracted artifact.
reproduce-fast: data-check
	$(PY) scripts/run_reachable_ceiling.py
	$(PY) scripts/run_headroom_by_length.py
	$(PY) scripts/run_arrival_admission.py
	$(PY) scripts/run_arrival_diagnostics.py
	$(PY) scripts/run_belief_controls.py
	$(PY) scripts/run_capacity_ladder.py --out experiments/capacity_ladder_fixed.json
	$(PY) scripts/run_calibration_sensitivity.py
	$(PY) scripts/run_weight_sensitivity.py
	$(PY) scripts/run_tier_only.py
	$(PY) scripts/run_arrival_admission.py --ref-scale reuse --out experiments/arrival_admission_reuse.json
	$(PY) scripts/run_tier_only.py --ref-scale reuse
	# The estimated prior for unseen blocks (V-C), equal-exposure diagnostics, the length dependence
	# of the reachable share (V-B); notebook AS.
	$(PY) scripts/run_hazard_prior.py
	$(PY) scripts/run_hazard_prior.py --tier-only
	$(PY) scripts/run_hazard_prior.py --rescale-cstar
	$(PY) scripts/run_hazard_prior.py --rescale-cstar --tier-only
	$(PY) scripts/run_online_admission.py
	$(PY) scripts/run_reactive_cost.py
	$(PY) scripts/run_measured_migration.py   # from the committed raw A100 timings; no GPU needed
	$(PY) scripts/run_migration_ledger.py
	$(PY) scripts/run_equal_horizon.py
	$(PY) scripts/run_reachable_by_length.py
	# Blocks without evidence (V-A-C; notebook AZ-BD): the cheap pieces. The ladder itself (~1.5 h)
	# and the tie-rule check with its exhaustive toy search (~15 min) are in reproduce-full.
	$(PY) scripts/run_reuse_split.py
	$(PY) scripts/run_prefix_validity.py
	$(PY) scripts/run_modern_baselines.py
	$(PY) scripts/run_baseline_fairness.py     # seeds, bounded-ghost LFU, sketch W-TinyLFU (~3 min)
	$(PY) scripts/run_serving_tiers.py        # summary from the committed raw serving runs; no GPU needed
	$(PY) scripts/run_write_contract.py       # summary from the committed raw replay runs (A6000); no GPU needed
	$(PY) scripts/run_measured_table.py
	$(PY) scripts/run_irm_departure.py
	$(PY) scripts/run_age_rules.py
	$(PY) scripts/run_horizon.py
	$(PY) scripts/run_ski_rental.py
	$(PY) scripts/run_session_age.py
	$(PY) scripts/run_physical_ledger.py
	# Figures are byte-deterministic, so regenerating them from reproduced artifacts leaves the
	# committed PDF build manifest valid; without this step the figure guard reports them stale.
	$(PY) scripts/make_figures.py
	$(PY) scripts/check_paper_numbers.py

# --- tier 2: everything that does not cost money -------------------------------------------
reproduce-full: reproduce-fast
	$(PY) scripts/run_evidence_ladder.py
	$(PY) scripts/run_ceiling_ties.py
	$(PY) scripts/run_ties_by_capacity.py
	$(PY) scripts/run_lrb_seeds.py
	$(PY) scripts/run_reservation.py
	$(PY) scripts/run_reactive_real.py --lrb
	$(PY) scripts/run_lrb_retraction.py
	$(PY) scripts/run_lrb_sweep.py
	$(PY) scripts/run_split_sensitivity.py
	# The agentic source (kv-cache-tester; download per data/README.md): Table 2, Table 3, and the
	# eviction-signal inversion. None of these had a target until the 2026-10-19 pass.
	$(PY) scripts/run_source_stats.py
	$(PY) scripts/run_reactive_kvct.py
	$(PY) scripts/run_sampling_study.py --sizes 20,40 --draws 4
	# Table 3's left column: the retracted sorted-prefix runs, kept reproducible as the record.
	$(PY) scripts/train_kvct_placement.py --convs 40 --out experiments/kvct_placement_fixed.json
	for n in 70 100 150; do $(PY) scripts/train_kvct_placement.py --convs $$n --out experiments/kvct_placement_n$$n.json; done
	$(PY) scripts/run_locomo_power.py
	$(PY) scripts/make_figures.py
	$(PY) scripts/check_paper_numbers.py

# --- external replication: Alibaba's Bailian traces (several GB download; cited in V-C) -------
reproduce-external:
	$(PY) scripts/run_bailian.py --birthx
	$(PY) scripts/run_bailian_hazard.py
	$(PY) scripts/run_evidence_ladder.py --bailian
	$(PY) scripts/run_irm_departure.py --bailian
	$(PY) scripts/run_age_rules.py --bailian
	$(PY) scripts/check_paper_numbers.py

# A third-party simulator on its own public traces (section 5.10, notebook BK): builds PrefixSim at a pinned
# commit with one scoring patch, downloads its two traces at a pinned revision (~0.3 GB, SHA-256 checked),
# and runs ~3 h on 8 jobs. Needs CMake, Ninja, pkg-config, glib, zstd, xxhash (see the script's docstring).
CORI_DIR ?= /tmp/stoa-cori
PY27 ?= python2.7
reproduce-cori:
	$(PY) scripts/run_cori_tie_audit.py setup $(CORI_DIR)
	$(PY) scripts/run_cori_tie_audit.py run $(CORI_DIR) --python $(PY27) --jobs 48
	$(PY) scripts/run_cori_tie_audit.py collect $(CORI_DIR)

PREFIXSIM_DIR ?= /tmp/stoa-prefixsim
reproduce-prefixsim:
	$(PY) scripts/run_prefixsim_audit.py setup $(PREFIXSIM_DIR)
	$(PY) scripts/run_prefixsim_audit.py run $(PREFIXSIM_DIR) --jobs 8
	$(PY) scripts/run_prefixsim_audit.py collect $(PREFIXSIM_DIR)
	$(PY) scripts/run_prefixsim_audit.py mooncake $(PREFIXSIM_DIR)
	$(PY) scripts/check_paper_numbers.py

# --- tier 3: the two claims that need a paid third-party API --------------------------------
# Stated plainly rather than buried: these cannot be reproduced for free, and a committee
# member who discovers that halfway through a 2.5-hour run reports it as irreproducible.
reproduce-llm:
	@if [ -z "$$OPENAI_API_KEY" ]; then \
	  echo "OPENAI_API_KEY is unset."; \
	  echo "These two results call a hosted model at temperature=0 and cost about \$$5 total."; \
	  echo "They cannot be bit-reproduced even with a key: the served weights are not pinned."; \
	  echo "The shipped artifacts hold aggregates only; the paper does not cite them."; exit 1; fi
	$(PY) scripts/run_locomo_powered.py --judge
	$(PY) scripts/run_representation_axis.py --judge

figures:
	$(PY) scripts/make_figures.py

paper: figures
	cd paper && pdflatex -interaction=nonstopmode main && bibtex main \
	  && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
	$(PY) scripts/record_pdf_build.py
	$(PY) scripts/check_paper_numbers.py

clean:
	# main.bbl and main.blg are tracked (the checker reads main.blg); clean leaves them.
	rm -f paper/main.aux paper/main.log paper/main.out
