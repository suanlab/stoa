"""Artifact -> source modules each one encodes. Shared by check_paper_numbers.py and
record_provenance.py.

This used to live inline in check_paper_numbers.py, and record_provenance.py read it by
`exec`-ing a slice of that file's source -- fragile (any edit near the dict could change what
was executed) and a bad pattern to ship (audit L2). Both scripts now import it.

`verify.producer_problems` audits it against each producing script's imports, so an omission
fails the check rather than exempting an artifact from staleness tracking.
"""

# Scripts that read artifacts without producing them, and producers whose output name is built
# programmatically. Shared by the producer guard and by producer-script provenance (notebook BJ).
READERS = ("check_paper_numbers.py", "make_figures.py", "record_provenance.py", "artifact_deps.py",
           "record_pdf_build.py")
PRODUCERS = {"reactive_real_full_lrb.json": "run_reactive_real.py",
             "capacity_ladder_fixed.json": "run_capacity_ladder.py",
             # names built with f-strings or passed as --out (see the Makefile); before artifact_deps.py
             # joined READERS it named every artifact and so passed, wrongly, as their producer
             "kvct_placement_n70.json": "train_kvct_placement.py",
             "kvct_placement_n100.json": "train_kvct_placement.py",
             "kvct_placement_n150.json": "train_kvct_placement.py",
             "hazard_prior.json": "run_hazard_prior.py",
             "hazard_prior_rescaled.json": "run_hazard_prior.py",
             "hazard_prior_tier_rescaled.json": "run_hazard_prior.py",
             "arrival_admission_reuse.json": "run_arrival_admission.py",
             "prefix_features.json": "run_prefix_features.py",
             "prefix_features_tier.json": "run_prefix_features.py"}

DEPENDS_ON = {
    # artifact -> modules whose behaviour it encodes. Audited against each producing script's
    # direct imports by verify.producer_problems, which is how the omissions below were found:
    # four artifacts that load the Mooncake traces had not declared mooncake.py (§AO).
    "arrival_admission.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "credit.py",
                               "eval/oracle.py", "gnn.py", "simulator.py"),
    "tier_only.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "credit.py", "eval/oracle.py",
                       "gnn.py", "simulator.py", "environment.py"),
    "arrival_diagnostics.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py"),
    "weight_sensitivity.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py"),
    "source_stats.json": ("traces.py", "mooncake.py", "kvct.py"),
    "split_sensitivity.json": ("traces.py", "sequential.py", "mooncake.py", "gbdt.py"),
    "reactive_kvct_sweep.json": ("traces.py", "eval/online.py", "kvct.py"),
    "capacity_ladder_fixed.json": ("traces.py", "sequential.py", "gbdt.py", "mooncake.py"),
    "calibration_sensitivity.json": ("traces.py", "sequential.py", "calibration.py", "simulator.py",
                                     "environment.py", "mooncake.py"),
    "belief_controls.json": ("traces.py", "sequential.py", "mooncake.py"),
    "reactive_real_full_lrb.json": ("traces.py", "eval/online.py", "experts.py", "lrb.py", "mooncake.py"),
    "lrb_retraction.json": ("traces.py", "lrb.py", "eval/online.py", "mooncake.py"),
    "eval_locomo_powered.json": ("eval/memqa.py", "stats.py", "eval/locomo.py",
                                 "eval/retrieval.py", "llm.py"),
    "representation_axis.json": ("eval/representation.py", "stats.py", "eval/locomo.py",
                                 "eval/memqa.py", "llm.py"),
    "locomo_power.json": ("stats.py", "eval/locomo.py", "eval/memqa.py",
                          "eval/retrieval.py", "llm.py"),
    "lrb_sweep.json": ("traces.py", "lrb.py", "eval/online.py", "mooncake.py"),
    "sampling_study.json": ("traces.py", "kvct.py", "sequential.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py"),
    "kvct_placement_fixed.json": ("traces.py", "kvct.py", "sequential.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py"),
    "kvct_placement_n70.json": ("traces.py", "kvct.py", "sequential.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py"),
    "kvct_placement_n100.json": ("traces.py", "kvct.py", "sequential.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py"),
    "kvct_placement_n150.json": ("traces.py", "kvct.py", "sequential.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py"),
    # 2026-10-19 experiments (notebook AS)
    "hazard_prior.json": ("traces.py", "sequential.py", "mooncake.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py", "environment.py"),
    "hazard_prior_tier.json": ("traces.py", "sequential.py", "mooncake.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py", "environment.py", "causal.py"),
    "arrival_admission_reuse.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py"),
    "tier_only_reuse.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py", "environment.py"),
    "bailian_reachable_birthx.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py"),
    "bailian_hazard_birthx.json": ("traces.py", "sequential.py", "mooncake.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py", "environment.py"),
    # derived from tier_costs_a100.json (raw hardware timings) and online_admission.json; no module
    "prefix_validity.json": (),
    "reservation.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py", "eval/oracle.py"),
    "session_age.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py", "eval/oracle.py"),
    "ski_rental.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py", "eval/oracle.py", "causal.py", "credit.py", "gnn.py"),
    "irm_departure.json": ("traces.py", "mooncake.py"),
    "irm_departure_bailian.json": ("traces.py", "mooncake.py"),
    "eval_window.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py"),
    "age_rules.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py"),
    "age_rules_bailian.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py"),
    "serving_tiers_a100.json": (),
    # third-party simulator (PrefixSim, pinned and patched) on its public traces; no module of ours
    "prefixsim_matching.json": (),
    "prefixsim_mooncake.json": (),
    "write_contract_a6000.json": (),
    "blocking_toggle_a100.json": (),
    # third-party simulator (Cori, pinned, Python 2.7) on its own traces; no module of ours
    "cori_ties.json": (),
    "measured_table.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py", "eval/oracle.py", "causal.py", "credit.py", "gnn.py"),
    "reuse_split.json": ("traces.py", "mooncake.py"),
    "evidence_ladder_bailian.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py"),
    "ceiling_ties.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py", "eval/oracle.py"),
    "physical_ledger.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py", "eval/oracle.py"),
    "lrb_seeds.json": ("traces.py", "lrb.py", "eval/online.py", "mooncake.py"),
    "ties_by_capacity.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py", "eval/oracle.py"),
    "modern_baselines.json": ("eval/online.py", "modern.py", "mooncake.py", "traces.py", "simulator.py"),
    "baseline_fairness.json": ("eval/online.py", "experts.py", "modern.py", "mooncake.py", "traces.py", "simulator.py"),
    "evidence_ladder.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py", "environment.py"),
    "measured_migration.json": (),
    "migration_ledger.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "simulator.py", "environment.py", "credit.py", "eval/oracle.py", "gnn.py"),
    "reactive_cost.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "simulator.py", "environment.py", "credit.py", "eval/oracle.py", "gnn.py"),
    "hazard_prior_rescaled.json": ("traces.py", "sequential.py", "mooncake.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py", "environment.py"),
    "hazard_prior_tier_rescaled.json": ("traces.py", "sequential.py", "mooncake.py", "credit.py", "eval/oracle.py", "gnn.py", "simulator.py", "environment.py"),
    "prefix_features.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "simulator.py", "environment.py"),
    "prefix_features_tier.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "simulator.py", "environment.py"),
    "unreachability_law.json": ("traces.py", "mooncake.py"),
    "online_admission.json": ("traces.py", "sequential.py", "mooncake.py", "causal.py", "simulator.py", "environment.py", "credit.py", "eval/oracle.py", "gnn.py"),
    "reachable_by_length.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py"),
    "equal_horizon.json": ("traces.py", "mooncake.py", "causal.py"),
    "admission_filter.json": ("traces.py", "eval/online.py", "mooncake.py"),
    "reachable_ceiling.json": ("traces.py", "sequential.py", "mooncake.py", "simulator.py"),
    "headroom_by_length.json": ("traces.py", "sequential.py", "mooncake.py"),
}
