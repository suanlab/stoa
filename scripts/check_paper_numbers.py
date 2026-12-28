#!/usr/bin/env python3
"""Check every headline number in the paper against the artifact it came from.

The tenth defect in the paper's own catalog was believing an edit script's success message
instead of checking the file. This script is that lesson applied to the paper: it reads the
JSON artifacts, recomputes each claimed quantity, and greps the LaTeX source for the string
that should carry it. A number that drifts when an experiment is re-run -- which is exactly
what happens when a script's defaults change or an artifact is regenerated at a new scale --
fails here rather than reaching a reviewer.

It checks the SOURCE, not the log or the PDF text, because the PDF can be stale and the log
reports success for edits that matched nothing.

Exit status is 0 when every check passes, 1 otherwise.
Usage:  python3 scripts/check_paper_numbers.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
import re

_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from stoa import verify  # noqa: E402

def _paper_sources() -> list[Path]:
    """main.tex and every file it \\inputs, recursively: what the build reads. Globbing sections/ instead
    let a file dropped from main.tex keep satisfying its checks (notebook BN)."""
    out, todo = [], [ROOT / "paper" / "main.tex"]
    while todo:
        f = todo.pop(0)
        if f in out or not f.exists():
            continue
        out.append(f)
        for m in re.findall(r"^[^%\n]*\\input\{([^}]+)\}", f.read_text(), re.M):
            todo.append(ROOT / "paper" / (m if m.endswith(".tex") else m + ".tex"))
    return out


PAPER_SOURCES = _paper_sources()
_RAW = " ".join(p.read_text() for p in PAPER_SOURCES)
# Collapse runs of whitespace. LaTeX table columns are padded for readability in the source,
# so an otherwise-correct needle fails on cosmetic alignment -- which teaches you to ignore
# the checker. Whitespace is the one difference that never changes a number.
TEX = re.sub(r"\s+", " ", _RAW)

failures: list[str] = []
_orphans = sorted(set((ROOT / "paper" / "sections").glob("*.tex")) - set(PAPER_SOURCES))
if _orphans:
    failures.append("section files the build does not read (delete them or \\input them): "
                    + ", ".join(o.name for o in _orphans))
checked = 0


_LOADED: list[str] = []


# Results this paper deliberately omits: they depend on a paid hosted model, and the EA&B category
# requires every result to be reproducible from the artifact ("there are no excuses"). The
# artifacts stay in experiments/ and their claims stay in this file for the record (they back
# the PVLDB version, git tag pvldb-final-2026-09); they are skipped by name, loudly, rather than
# deleted. See docs/claims_dependency.md §AO.
NOT_IN_THIS_PAPER = {"eval_locomo_powered.json", "representation_axis.json",
                     "locomo_power.json", "eval_locomo_leakfree.json"}


def load(name):
    """Read an artifact, recording the name so the staleness map can be audited against it."""
    if name in NOT_IN_THIS_PAPER:
        print(f"\n[skip] {name}: not in this paper (LLM-dependent; omitted for EA&B)")
        return None
    _LOADED.append(name)
    p = EXP / name
    return json.loads(p.read_text()) if p.exists() else None


_ASSERTED: list[str] = []


# Claims about the per-tier tables of the reaction section (adaptive and LRB), which the paper no longer prints
# (notebook BV): the artifacts and the code that derives the rows stay, the assertion that the paper prints them
# is skipped by name, loudly, so that it cannot pass by matching something else.
RETIRED = (r"envelope \(", r"table row$", r"^ARC ghost-hit", r"^reaction: whole-trace singletons", r"^censored share",
           r"^repaired LRB sweep", r"LRB band$", r"^widest disagreement between the two repairs", r"^LRB seed spread",
           r"^LRB smallest margin")


def claim(label: str, needle: str, derived, source: str) -> None:
    """Assert `needle` appears in the LaTeX source, and report what the artifact says.

    `derived` is the value recomputed from the artifact, printed alongside so a mismatch is
    diagnosable rather than just red.
    """
    global checked
    if any(re.search(p, label) for p in RETIRED):
        print(f"  [gone] {label:<52} not printed since the per-tier tables left the paper (notebook BV)")
        return
    checked += 1
    _ASSERTED.append(str(needle))
    _n = re.sub(r"\s+", " ", needle)
    _pat = (r"(?<![\d.,])" if _n[:1].isdigit() else "") + re.escape(_n) + (r"(?!\d)" if _n[-1:].isdigit() else "")
    ok = re.search(_pat, TEX) is not None
    print(f"  [{'ok ' if ok else 'MISS'}] {label:<52} {derived}   ({source})")
    if not ok:
        failures.append(f"{label}: expected {needle!r} in the paper source, from {source}")


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}"


print("Checking paper claims against experiments/*.json\n")

# --- reactive tiering + ARC + LRB -------------------------------------------------
d = load("reactive_real_full_lrb.json")   # no fallback: reactive_real_full.json has no target
if d:
    print("reactive (experiments/reactive_real_full_lrb.json)")
    for trace in ("toolagent", "conversation"):
        rows = d["traces"][trace]["rows"]
        vals = [r["best_reactive_over_belady"] for r in rows]
        # Derived, not hardcoded: an earlier version pinned "75--99" as a literal and went
        # stale the moment two more policies entered the envelope.
        claim(f"{trace} envelope (all policies)", f"{pct(min(vals))}--{pct(max(vals))}",
              f"{pct(min(vals))}-{pct(max(vals))}%", "best_reactive_over_belady")
        # The abstract calls one of these bands "forecast nothing". Only the pure-rule band
        # qualifies: at a 2% tier the full envelope is attained by LeCaR, a learner.
        pure = [max(r["lru"], r["h2o"], r["static"]) / r["belady"] for r in rows]
        claim(f"{trace} envelope (pure rules only)",
              f"{pct(min(pure))}--{pct(max(pure))}",
              f"{pct(min(pure))}-{pct(max(pure))}%", "lru/h2o/static only")
        # Reconstruct each LaTeX table row exactly as the paper should print it. Checking the
        # whole row rather than each number separately is what makes this a real check: a
        # lone "29.4" could match anything on the page.
        for r in rows:
            b = r["belady"]
            # LRB is deliberately absent: its repaired value is a band, reported in its own
            # paragraph. Asserting the broken point value here would re-import the retracted
            # number through the checker.
            cells = [max(r["lru"], r["h2o"], r["static"]) / b] + [
                r[k] / b for k in ("arc", "lecar", "cacheus")]
            best = max(cells)
            row = " & ".join((f"\\textbf{{{pct(c, 1)}}}" if c == best else pct(c, 1))
                             for c in cells)
            claim(f"{trace} {r['cache_frac']:.0%} table row", row, row, "reactive row")

    # The adaptive/learned family vs the best pure rule -- the paper's "at most 4.6 points".
    gains = []
    for t in d["traces"].values():
        for r in t["rows"]:
            b = r["belady"]
            pure = max(r["lru"], r["h2o"], r["static"]) / b
            soph = max(r[k] / b for k in ("arc", "lecar", "cacheus"))
            gains.append(soph - pure)
    claim("max gain of any adaptive/learned policy", f"{100 * max(gains):.1f} points",
          f"{100 * max(gains):+.1f} pts (min {100 * min(gains):+.1f})", "arc/lecar/cacheus/lrb")
    ghosts = [r["arc_ghost_hit_rate_of_misses"]
              for t in d["traces"].values() for r in t["rows"]]
    claim("ARC ghost-hit rate range", f"{pct(min(ghosts), 1)}--{pct(max(ghosts), 1)}",
          f"{pct(min(ghosts), 1)}-{pct(max(ghosts), 1)}%", "arc_ghost_hit_rate_of_misses")

# --- LoCoMo power analysis --------------------------------------------------------
# §5.7's sample sizes reproduce exactly from the powered run's stored discordance counts --
# they were correct all along and simply had no assertion, which is how a number survives
# twelve passes unwatched. Derived here rather than regenerated: the artifact holds the raw
# counts, and the paid LLM run that produced it need not be repeated to check arithmetic.
d = load("eval_locomo_powered.json")
if d:
    from stoa.stats import n_for_power_mcnemar
    print("\nLoCoMo required sample size (experiments/eval_locomo_powered.json)")
    thr, n_arm = d["bonferroni_threshold"], 300
    sizes, sizes_uncorr = [], []
    for c in d["contrasts"]:
        if c.get("high") != "stoa" or c.get("low") != "random":
            continue
        hi, lo = c["discordant_high"], c["discordant_low"]
        p_disc, p_fav = (hi + lo) / n_arm, hi / (hi + lo)
        sizes.append(n_for_power_mcnemar(p_disc, p_fav, alpha=thr, seed=0))
        sizes_uncorr.append(n_for_power_mcnemar(p_disc, p_fav, alpha=0.05, seed=0))
    if len(sizes) == 3:
        claim("n per arm at the corrected threshold",
              f"{sizes[0]}, {sizes[1]} and {sizes[2]} questions per arm",
              f"alpha={thr}", "n_for_power_mcnemar on discordant counts")
        claim("n per arm at an uncorrected 0.05",
              f"{sizes_uncorr[0]}, {sizes_uncorr[1]} and {sizes_uncorr[2]}",
              "alpha=0.05", "the sizing mistake an earlier revision made")

d = load("locomo_power.json")
if d:
    print("\nLoCoMo power (experiments/locomo_power.json)")
    # The pilot is now background: the paper cites it for the sample size it demanded, which
    # is what motivated the re-run. Numbers the paper no longer states are not checked --
    # a checker that asserts absent claims trains you to ignore it.
    surv = sum(r["n_surviving_correction"] for r in d["runs"].values())
    assert surv == 0, "pilot survivors changed; the paper says none survived"
    ns = [r["n_per_arm_for_80pct_power"] for r in d["power"]
          if r["high"] == "stoa" and r["low"] == "random" and r["n_per_arm_for_80pct_power"]]
    claim("pilot: n demanded for placement vs random", f"{min(ns)}--{max(ns)}",
          f"{min(ns)}-{max(ns)}", "n_per_arm_for_80pct_power")

# --- hardware-derived cost-model sweep --------------------------------------------
d = load("calibration_sensitivity.json")
if d:
    print("\ncalibration sweep (experiments/calibration_sensitivity.json)")
    s2 = d["summary"]
    n_nm, n_tot = len(s2["non_monotonic"]), s2["n_models"] * s2["n_devices"]
    claim("non-monotonic device classes", f"{n_nm} of the {n_tot}",
          f"{n_nm}/{n_tot}", "non_monotonic")

# --- LoCoMo at adequate scale (paired tests) ---------------------------------------
d = load("eval_locomo_powered.json")
if d:
    print("\nLoCoMo powered (experiments/eval_locomo_powered.json)")
    c = d["config"]
    claim("scored questions per arm", str(c["n_scored_per_arm"]),
          str(c["n_scored_per_arm"]), "n_scored_per_arm")
    for i, f in enumerate(d["budget_fractions"]):
        row = " & ".join(
            (f"\\textbf{{{d['accuracy'][m][i] * 100:.1f}}}"
             if d["accuracy"][m][i] == max(d["accuracy"][k][i] for k in d["accuracy"])
             else f"{d['accuracy'][m][i] * 100:.1f}")
            for m in ("stoa", "random", "centrality", "retrieval"))
        claim(f"accuracy row @{f:.0%}", row, row, "accuracy")
    words = {4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}
    n_s, n_c = d["n_surviving_correction"], len(d["contrasts"])
    claim("comparisons surviving correction",
          f"{words.get(n_s, str(n_s))} of the {words.get(n_c, str(n_c)).lower()} comparisons",
          f"{n_s}/{n_c}", "n_surviving_correction")
    # retrieval must lead in every dialogue at every budget for the "10 of 10" claim
    r = [x for x in d["contrasts"] if x["high"] == "retrieval"]
    lo = min(x["dialogues_favouring_high"] for x in r)
    claim("dialogues favouring retrieval", f"{lo} of 10", f"{lo}/10", "dialogues_favouring_high")
    unresolved = [x for x in d["contrasts"]
                  if x["low"] == "random" and x["mcnemar_p"] >= d["bonferroni_threshold"]]
    ps = sorted(x["mcnemar_p"] for x in unresolved)
    if len(ps) == 3:
        claim("unresolved p-values", f"$p = {ps[0]:.3f}$, ${ps[1]:.3f}$ and ${ps[2]:.3f}$",
              f"{ps[0]:.3f}/{ps[1]:.3f}/{ps[2]:.3f}", "mcnemar_p")

# --- representation axis ------------------------------------------------------------
d = load("representation_axis.json")
if d:
    print("\nrepresentation axis (experiments/representation_axis.json)")
    for r in d["rows"]:
        cells = [r["acc_plaintext"], r["acc_summary"], r["acc_extract"]]
        best = max(cells)
        row = " & ".join((f"\\textbf{{{c * 100:.1f}}}" if c == best else f"{c * 100:.1f}")
                         for c in cells)
        claim(f"accuracy row @{r['budget_frac']:.0%}", row, row, "rows")
    cr = d["compression_ratio"]
    claim("compression ratios", f"summary ${cr['summary']:.2f}\\times$, extract "
                                f"${cr['extract']:.2f}\\times$",
          f"summary {cr['summary']:.2f}, extract {cr['extract']:.2f}", "compression_ratio")
    thr = 0.05 / len(d["contrasts"])
    surv = sum(1 for c in d["contrasts"] if c["mcnemar_p"] < thr)
    assert surv == 0, "a representation comparison now survives; update the paper's claim"
    best_p = min(c["mcnemar_p"] for c in d["contrasts"])
    claim("best raw p", f"raw $p = {best_p:.3f}$", f"{best_p:.3f}", "mcnemar_p")
    claim("correction threshold", f"{thr:.5f}", f"{thr:.5f}", "bonferroni")
    disc = [f"{c['discordant_mode']}--{c['discordant_plaintext']}"
            for c in d["contrasts"] if c["mode"] == "summary"]
    claim("summary discordant pairs", ", ".join(disc), ", ".join(disc), "discordant")

# --- sampling study (cut from the paper 2026-11-24, notebook BN; the artifact keeps it) ---------------
if True:
    # Guard: the discarded z-based figures must not reappear anywhere in the paper.
    for stale in ("$\\pm126$ points", "$\\pm660$"):
        if stale in TEX and "earlier revision" not in TEX:
            failures.append(f"stale z-based interval {stale!r} still asserted in the paper")

# A checker that passes when it checked nothing is worse than no checker: it stamps a
# paper as verified on a machine where the artifacts were never generated. Require both a
# minimum number of checks and that every artifact the paper depends on is present.

# --- blocks without evidence: the tie rule, the ladder, where reuse falls (V-A..C; notebook AZ, BA) --
PROD = ("conversation", "toolagent")
_el, _rs, _ct = load("evidence_ladder.json"), load("reuse_split.json"), load("ceiling_ties.json")
_hz, _hzt = load("hazard_prior.json"), load("hazard_prior_tier.json")


def f1(v):
    return f"{v:.1f}".replace("-0.0", "0.0")


if _el and _rs and _ct and _hz and _hzt:
    print("\nblocks without evidence (evidence_ladder, reuse_split, ceiling_ties, hazard_prior*)")

    def L(t, sp, a, split=0.5):
        return [r for r in _el["rows"] if r["trace"] == t and r["actions"] == a and r["split"] == split][0][
            "captured_pct"][sp]

    def ER(t, split=0.5):
        return [r for r in _el["rows"] if r["trace"] == t and r["split"] == split and r["actions"] == "tier"][0]

    def HZ(t, rows):
        return [r["captured_pct"] for r in rows if r["trace"] == t and r["arm"] == "hazard-new"
                and r["tie"] == "new-behind"][0]

    # the ladder's claim that deadness is all of visible clairvoyance on production, at every split
    assert all(abs(r["captured_pct"]["dead-known"] - r["captured_pct"]["visible-dead-last"]) < 1e-9
               for r in _el["rows"] if r["trace"] in PROD), "dead-known != visible-dead-last on production"
    dead = [ER(t)["dead_visible_pct"] for t in PROD]
    claim("dead share, bold", f"\\textbf{{{dead[0]:.1f}\\% and {dead[1]:.1f}\\%}}", "", "evidence_ladder")
    _so = {r["trace"]: r["captured_pct"]["seen-once-last"] for r in _el["rows"] if r["split"] == 0.5 and r["actions"] == "all"}
    claim("dead share, abstract", f"never read again, {dead[0]:.1f}\\% and {dead[1]:.1f}\\% of those seen on two Mooncake traces", "", "evidence_ladder")
    _ds = [r["dead_visible_pct"] for r in _el["rows"] if r["trace"] in PROD]
    claim("dead share across splits", f"and {min(_ds):.1f}--{max(_ds):.1f}\\% across splits", "", "evidence_ladder")
    claim("dead share, synthetic", f"({ER('synthetic')['dead_visible_pct']:.1f}\\% on the synthetic", "", "evidence_ladder")
    _rsm = {r["trace"]: r for r in _rs["rows"] if r["split"] == 0.5}
    assert all(abs(_rsm[t]["dead_visible_pct"] - ER(t)["dead_visible_pct"]) < 1e-9 for t in _rsm), "two dead shares"

    def _thou(n):
        return f"{n:,}".replace(",", "{,}")
    claim("live visible blocks and their reuse",
          f"{_thou(_rsm['conversation']['n_live_visible'])} and {_thou(_rsm['toolagent']['n_live_visible'])}"
          f" blocks, carry {_rsm['conversation']['reuse_on_live_visible_pct']:.1f}\\% and "
          f"{_rsm['toolagent']['reuse_on_live_visible_pct']:.1f}\\%", "", "reuse_split")
    claim("reuse on new blocks", f"{_rsm['conversation']['reuse_on_new_pct']:.1f}\\% and "
          f"{_rsm['toolagent']['reuse_on_new_pct']:.1f}\\%. A policy", "", "reuse_split")
    # the tie-rule table and its prose
    T = ("conversation", "toolagent", "synthetic")
    claim("ladder: dead first", "visible futures, dead first & " + " & ".join(
        f1(L(t, "visible-dead-first", "tier")) for t in T) + " \\\\", "", "evidence_ladder")
    claim("dead last: synthetic", f"({f1(L('synthetic', 'visible-dead-last', 'tier'))}\\% on the\nsynthetic control)",
          "", "evidence_ladder")
    _gap = [r["captured_pct"]["visible-dead-last"] - r["captured_pct"]["visible-dead-first"]
            for r in _el["rows"] if r["trace"] in PROD and r["actions"] == "tier"]
    claim("tie-rule gap across splits", f"by {min(_gap):.0f}--{max(_gap):.0f} points", "", "evidence_ladder")
    _df = [L(t, "visible-dead-first", "tier") for t in PROD]
    _dl = [L(t, "visible-dead-last", "tier") for t in PROD]
    claim("references, bold", f"\\textbf{{{_df[0]:.1f}\\%\nand {_df[1]:.1f}\\%}}", "", "evidence_ladder")
    claim("references dead-last, bold", f"reaches \\textbf{{{_dl[0]:.1f}\\% and {_dl[1]:.1f}\\%}}", "", "evidence_ladder")
    claim("references, abstract", f"oracle's advantage to\n{_df[0]:.1f}\\% and {_df[1]:.1f}\\%; in a published", "", "evidence_ladder")
    claim("references dead-last, abstract", f"moves the reference from {_dl[0]:.1f}\\% and {_dl[1]:.1f}\\% of a hindsight", "",
          "evidence_ladder")
    claim("references, conclusion", f"reaches {min(_df):.0f}--{max(_df):.0f}\\% of\nthe oracle's advantage or "
          f"{min(_dl):.0f}--{max(_dl):.0f}\\%", "", "evidence_ladder")
    # the published convention and dead-last as computed by an independent producer
    for r in _ct["rows"]:
        assert abs(r["published_ceiling_pct"] - L(r["trace"], "visible-dead-first", r["actions"])) < 0.01, r
        assert abs(r["dead_last_ceiling_pct"] - L(r["trace"], "visible-dead-last", r["actions"])) < 0.01, r
    _toy = _ct["toys"]["tier"]
    claim("exhaustive toys", f"visible blocks beats the dead-first reference in {_toy['published_above_exhaustive']} "
          f"and the dead-last one in {_toy['dead_last_above_exhaustive']}", "", "ceiling_ties")
    # the ladder table
    _hzv = {t: HZ(t, _hzt["rows"]) for t in T}
    claim("ladder: seen-once", "\\emph{causal:} seen-once behind new & " + " & ".join(
        f1(L(t, "seen-once-last", "tier")) for t in T) + " \\\\", "", "evidence_ladder")
    claim("ladder: prior", "\\emph{causal:} estimated prior & " + " & ".join(
        f1(_hzv[t]) for t in T) + " \\\\", "", "hazard_prior_tier")
    claim("ladder: dead-known", "which visible blocks are dead & " + " & ".join(
        f1(L(t, "dead-known", "tier")) for t in T) + " \\\\", "", "evidence_ladder")
    claim("ladder: dead-last", "visible futures, dead last & " + " & ".join(
        f1(L(t, "visible-dead-last", "tier")) for t in T) + " \\\\", "", "evidence_ladder")
    _rem = [100 - L(t, "visible-dead-last", "tier") for t in PROD]
    claim("remainder: order among new blocks", f"What remains, {min(_rem):.0f}--{max(_rem):.0f}\\%", "",
          "evidence_ladder")
    _p = [ER(t)["seen_once_precision_for_dead"] for t in PROD]
    _rc_ = [ER(t)["seen_once_recall_for_dead"] for t in PROD]
    claim("seen-once precision", f"dead with probability {_p[0]:.2f} and {_p[1]:.2f}", "", "evidence_ladder")
    claim("seen-once recall", f"{100*min(_rc_):.0f}--{100*max(_rc_):.0f}\\% of the dead ones", "", "evidence_ladder")
    _so = [L(t, "seen-once-last", "tier") for t in PROD]
    claim("seen-once rule, abstract", f"recovers {_so[0]:.1f}\\% and {_so[1]:.1f}\\%", "", "evidence_ladder")
    claim("seen-once rule, V-C", f"captures {_so[0]:.1f}\\%\nand {_so[1]:.1f}\\%", "", "evidence_ladder")
    claim("seen-once rule, intro", f"captures {_so[0]:.1f}\\% and {_so[1]:.1f}\\% of the advantage", "",
          "evidence_ladder")
    _sos = [r["captured_pct"]["seen-once-last"] for r in _el["rows"] if r["trace"] in PROD and r["actions"] == "tier"]
    claim("seen-once across splits", f"({min(_sos):.1f}--{max(_sos):.1f}\\% across splits)", "", "evidence_ladder")
    _sy = [r for r in _el["rows"] if r["trace"] == "synthetic" and r["actions"] == "tier"]
    claim("synthetic dead range", f"fewer blocks\nare dead ({min(r['dead_visible_pct'] for r in _sy):.0f}--"
          f"{max(r['dead_visible_pct'] for r in _sy):.0f}\\%)", "", "evidence_ladder")
    claim("synthetic seen-once range", f"captures {min(r['captured_pct']['seen-once-last'] for r in _sy):.1f}--"
          f"{max(r['captured_pct']['seen-once-last'] for r in _sy):.1f}\\%", "", "evidence_ladder")
    _hp = [_hzv[t] for t in PROD]
    _ha = [HZ(t, _hz["rows"]) for t in PROD]
    claim("prior, tier-only", f"It captures {_hp[0]:.1f}\\% and {_hp[1]:.1f}\\%, and nothing on the synthetic control",
          "", "hazard_prior_tier")
    claim("prior, intro", f"an estimated prior for new blocks {_hp[0]:.1f}\\% and {_hp[1]:.1f}\\%", "", "hazard_prior_tier")
    assert abs(_hzv["synthetic"]) < 0.05, "the paper says the prior captures nothing on synthetic (tier-only)"
    # The estimate is tie-invariant by construction; assert it rather than trust it.
    for _rows in (_hz["rows"], _hzt["rows"]):
        _bt = {(r["trace"], r["arm"], r["tie"]): r["captured_pct"] for r in _rows}
        assert all(abs(v - _bt[(t, a, "new-ahead" if tie == "new-behind" else "new-behind")]) < 1e-9
                   for (t, a, tie), v in _bt.items()), "the estimated prior depends on the tie convention"
    est = _hz["estimates"]
    _e = [est[t] for t in PROD]
    _m = lambda i: f"{_e[0]['m_by_count_bin'][i]:.2f} and {_e[1]['m_by_count_bin'][i]:.2f}"   # noqa: E731
    claim("new vs seen-once, twice, three times",
          f"reused before the real split {_e[0]['h_new']:.2f} and {_e[1]['h_new']:.2f} times each, more than blocks "
          f"then seen once ({_m(0)}) or\ntwice ({_m(1)}) and less than blocks seen three times ({_m(2)})", "",
          "h_new, m(1..3)")
    assert all(2 < est[t]["c_star"] < 3 for t in PROD), "the paper places new blocks between count 2 and 3"
    _hzr, _hztr = load("hazard_prior_rescaled.json"), load("hazard_prior_tier_rescaled.json")
    if _hzr and _hztr:
        _dv = []
        for _x, _y in ((_hz, _hzr), (_hzt, _hztr)):
            _yy = {(r["trace"], r["arm"], r["tie"]): r["captured_pct"] for r in _y["rows"]}
            _dv += [abs(r["captured_pct"] - _yy[(r["trace"], r["arm"], r["tie"])]) for r in _x["rows"]
                    if r["trace"] in PROD and r["arm"] == "hazard-new"]
        claim("hazard rescale sensitivity", f"by at most {max(_dv):.1f}\npoints on the production traces", "",
              "rescaled c*")

# The ladder on Alibaba's traces (V-C; notebook BA)
_elb = load("evidence_ladder_bailian.json")
if _elb:
    _b = [r for r in _elb["rows"] if r["actions"] == "tier" and r["split"] == 0.5]
    assert len(_b) == 4 and all(abs(r["captured_pct"]["dead-known"] - r["captured_pct"]["visible-dead-last"]) < 1e-9
                                for r in _b), "Bailian: deadness no longer equals visible clairvoyance"

    def _rng(key, sub=None):
        v = [r[key] if sub is None else r[key][sub] for r in _b]
        return f"{min(v):.1f}--{max(v):.1f}"
    claim("Bailian ladder", f"{_rng('dead_visible_pct')}\\% of visible blocks are dead, the reference moves from "
          f"{_rng('captured_pct', 'visible-dead-first')}\\% with\ndead blocks first to "
          f"{_rng('captured_pct', 'visible-dead-last')}\\% with them last", "", "evidence_ladder_bailian")
    claim("Bailian seen-once", f"the seen-once rule captures {_rng('captured_pct', 'seen-once-last')}\\%", "",
          "evidence_ladder_bailian")
    _th = [r for r in _b if r["trace"] == "thinking"][0]
    assert _th["captured_pct"]["seen-once-last"] > 1.0, "the paper says the seen-once rule gains on thinking"

# Why: departure from stationarity (H1), censoring (H6), age rules (H2) (V-B; notebook BF)
_ir, _irb, _hz6, _ar2 = (load("irm_departure.json"), load("irm_departure_bailian.json"), load("eval_window.json"),
                         load("age_rules.json"))
if _ir and _irb and _hz6 and _ar2:
    print("\nwhy (irm_departure*, horizon, age_rules)")
    _R = {t: {r["k"]: r["rho"] for r in v["as_recorded"]["by_k"]} for t, v in _ir["traces"].items()}
    _S = {t: {r["k"]: r["rho"] for r in v["shuffled_control"]["by_k"]} for t, v in _ir["traces"].items()}
    claim("shuffled control rho_1", f"blocks seen once is {_S['conversation'][1]:.2f} and {_S['toolagent'][1]:.2f}",
          "", "irm_departure")
    # twenty shuffles and chunked shuffles (notebook BJ)
    _sd = {t: _ir["traces"][t]["shuffle_seeds"] for t in PROD}
    _r1 = [x for t in PROD for x in _sd[t]["rho_range"]["1"]]
    claim("rho_1 over twenty shuffles", f"{min(_r1):.2f}--{max(_r1):.2f} over twenty shuffles", "", "irm_departure")
    assert len(_sd["conversation"]["seeds"]) == 20
    assert max(abs(x) for t in PROD for x in _sd[t]["gt_minus_actual_range"]) < 0.045, "the paper says within 0.04"
    _r35 = [x for t in PROD for k in ("3", "4", "5") for x in _sd[t]["rho_range"][k]]
    claim("rho k>=3 shuffles", f"tight ({min(_r35):.2f}--{max(_r35):.1f})", "", "irm_departure")
    _ch = {(t, c): [r["rho"] for r in _ir["traces"][t]["chunk_shuffles"][c]["by_k"] if r["k"] == 1][0]
           for t in PROD for c in ("100", "1000", "3000")}
    claim("chunk shuffles", f"reach {_ch[('conversation', '1000')]:.2f} and {_ch[('toolagent', '1000')]:.2f} "
          f"({_ch[('conversation', '100')]:.2f} and {_ch[('toolagent', '100')]:.2f} with 100-request chunks, "
          f"{_ch[('conversation', '3000')]:.2f} and {_ch[('toolagent', '3000')]:.2f} with 3,000)", "", "irm_departure")
    assert all(_ch[(t, "1000")] >= 0.5 for t in PROD), "registered: not local structure"
    assert not all(_ch[(t, "1000")] >= 0.8 for t in PROD), "the paper says the test does not settle drift on both"
    for _t in PROD:
        _g = _ir["traces"][_t]["shuffled_control"]
        assert abs(_g["good_turing_missing_mass"] - _g["post_split_access_share_new"]) < 0.002, _t
    _r14 = [_R[t][k] for t in PROD for k in (1, 2, 3, 4)]
    claim("rho k=1..4 production", f"reused\n{min(_r14):.2f}--{max(_r14):.2f} times as often", "", "irm_departure")
    claim("overprediction factor, intro", f"overpredict a seen block's reuse {1/max(_r14):.1f} to {1/min(_r14):.1f} times",
          "", "irm_departure")
    claim("rho k=5 production", f"({_R['conversation'][5]:.2f} and {_R['toolagent'][5]:.2f} for blocks seen five times)",
          "", "irm_departure")
    _ar = {t: _ir["traces"][t]["as_recorded"] for t in PROD}
    claim("new-block share vs missing mass", f"blocks receive {100*_ar['conversation']['post_split_access_share_new']:.1f}\\% and "
          f"{100*_ar['toolagent']['post_split_access_share_new']:.1f}\\% of the accesses after the split where the missing mass "
          f"predicts {100*_ar['conversation']['good_turing_missing_mass']:.1f}\\% and\n"
          f"{100*_ar['toolagent']['good_turing_missing_mass']:.1f}\\%", "", "irm_departure")
    _b1 = {t: [r["rho"] for r in v["as_recorded"]["by_k"] if r["k"] == 1][0] for t, v in _irb["traces"].items()}
    assert sum(1 for v in _b1.values() if v >= 0.8) < 2, "pre-registered H1 rejection on Alibaba"
    _three = sorted(v for t, v in _b1.items() if t != "traceB")
    claim("Alibaba rho_1", f"({_three[0]:.2f}--{_three[-1]:.2f} for blocks seen once); the fourth,\ntraceB, is close "
          f"to the model ({_b1['traceB']:.2f})", "", "irm_departure_bailian")
    # the departure does not predict the prior's gain (a sentence once said traceB "gains least")
    _bh = {r["trace"]: r["captured_pct"] for r in load("bailian_hazard_birthx.json")["rows"]
           if r["actions"] == "tier_only" and r["arm"] == "hazard-new" and r["tie"] == "new-behind"}
    assert min(_b1, key=_b1.get) == "thinking" and _bh["thinking"] < 0.05 and min(_bh, key=_bh.get) != "traceB"
    claim("prior vs departure", f"it gains {_bh['traceB']:.1f}\\% on traceB and nothing on thinking", "",
          "bailian_hazard_birthx + irm_departure_bailian")
    claim("synthetic rho_1", f"departs the other way ({_R['synthetic'][1]:.2f})", "", "irm_departure")
    _H = {(r["trace"], r["horizon_min"]): r for r in _hz6["rows"]}
    _end = {t: max((r for r in _hz6["rows"] if r["trace"] == t), key=lambda r: r["horizon_min"]) for t in PROD}
    claim("H6 dead share", f"moves the dead share from {_end['conversation']['dead_visible_pct']:.1f}\\% to\n"
          f"{_H[('conversation', 7.5)]['dead_visible_pct']:.1f}\\% on conversation and from "
          f"{_end['toolagent']['dead_visible_pct']:.1f}\\% to {_H[('toolagent', 7.5)]['dead_visible_pct']:.1f}\\% on toolagent, "
          f"by {_H[('conversation', 15.0)]['dead_visible_pct'] - _end['conversation']['dead_visible_pct']:.1f} and "
          f"{_H[('toolagent', 15.0)]['dead_visible_pct'] - _end['toolagent']['dead_visible_pct']:.1f} points", "", "eval_window")
    assert all(_H[(t, 15.0)]["dead_visible_pct"] - _end[t]["dead_visible_pct"] < 3 for t in PROD), "H6 registered"
    claim("H6 reference vs window", f"falls\nfrom {_H[('conversation', 7.5)]['captured_pct']['visible-dead-last']:.1f}\\% to "
          f"{_end['conversation']['captured_pct']['visible-dead-last']:.1f}\\% on conversation", "", "eval_window")
    _gp = [r["captured_pct"]["visible-dead-last"] - r["captured_pct"]["visible-dead-first"] for r in _hz6["rows"] if r["trace"] in PROD]
    claim("H6 tie gap", f"by {min(_gp):.0f}--{max(_gp):.0f} points at every length", "", "eval_window")
    _F = {(r["trace"], r["horizon_min"]): r for r in _hz6["fixed_capacity_rows"]}
    _Fend = {t: max((r for r in _hz6["fixed_capacity_rows"] if r["trace"] == t), key=lambda r: r["horizon_min"]) for t in PROD}
    claim("fixed-capacity reference", f"from {_F[('conversation', 7.5)]['captured_pct']['visible-dead-last']:.1f}\\% to "
          f"{_Fend['conversation']['captured_pct']['visible-dead-last']:.1f}\\% and from "
          f"{_F[('toolagent', 7.5)]['captured_pct']['visible-dead-last']:.1f}\\% to "
          f"{_Fend['toolagent']['captured_pct']['visible-dead-last']:.1f}\\%", "", "eval_window fixed")
    _gf = [r["captured_pct"]["visible-dead-last"] - r["captured_pct"]["visible-dead-first"]
           for r in _hz6["fixed_capacity_rows"] if r["trace"] in PROD]
    claim("fixed-capacity tie gap", f"moves it by {min(_gf):.0f}--{max(_gf):.0f} points. The", "", "eval_window fixed")
    claim("fixed-capacity seen-once", f"loses {-_F[('conversation', 7.5)]['captured_pct']['seen-once-last']:.1f}\\% and "
          f"{-_F[('toolagent', 7.5)]['captured_pct']['seen-once-last']:.1f}\\% at 7.5 minutes", "", "eval_window fixed")
    assert all(_F[(t, 7.5)]["gpu_slots_fixed"] > _F[(t, 7.5)]["gpu_slots_per_window"] for t in PROD)
    _A = {r["trace"]: r for r in _ar2["rows"]}
    claim("H2 precision", f"dead {100*_A['conversation']['precision_for_dead']['old-low-count-last']:.1f}\\% and "
          f"{100*_A['toolagent']['precision_for_dead']['old-low-count-last']:.1f}\\% of the time", "", "age_rules")
    assert all(0.45 < _A[t]["recall_for_dead"]["old-low-count-last"] < 0.55 for t in PROD), "the paper says half"
    claim("H2 primary", f"captures {_A['conversation']['captured_pct']['old-low-count-last']:.1f}\\% and\n"
          f"{_A['toolagent']['captured_pct']['old-low-count-last']:.1f}\\%, less than the seen-once rule", "", "age_rules")
    assert all(_A[t]["captured_pct"]["old-low-count-last"] < _A[t]["captured_pct"]["seen-once-last"] for t in PROD)
    claim("H2 exploratory old75", f"captures {_A['conversation']['captured_pct']['old75-last']:.1f}\\% and "
          f"{_A['toolagent']['captured_pct']['old75-last']:.1f}\\%", "", "age_rules")
    _ab = load("age_rules_bailian.json")
    if _ab:
        _B = {r["trace"]: r["captured_pct"] for r in _ab["rows"]}
        assert all(v["old-low-count-last"] < v["seen-once-last"] for v in _B.values()), "registered rule vs seen-once, Alibaba"
        assert sum(v["old75-last"] > v["seen-once-last"] for v in _B.values()) == 2, "old75 beats seen-once on two"
        claim("old75 on traceB", f"loses {-_B['traceB']['old75-last']:.1f}\\% on traceB", "", "age_rules_bailian")
        _every = [r["captured_pct"] for r in _ar2["rows"]] + list(_B.values())
        _rules = ("seen-once-last", "old-low-count-last", "old-last", "old-seen-once-last")
        assert all(v[r_] > 0 for v in _every for r_ in _rules), "every rule but old75 gains on every trace"
        assert min(v["old75-last"] for v in _every) < 0, "old75 loses on some trace"
        assert not any(all(v[r_] > v["seen-once-last"] for v in _every)
                       for r_ in ("old-low-count-last", "old-last", "old75-last", "old-seen-once-last")), \
            "a rule beats the seen-once rule on every trace"
    assert min(min(v for v in _A[t]["precision_for_dead"].values()) for t in PROD) >= 0.945, \
        "the paper says every rule's precision is 0.95 or more to two decimals"

# Reservation (H5) and session-level age (H8) (V-A, V-B; notebook BH)
_rv, _sa = load("reservation.json"), load("session_age.json")
if _rv and _sa:
    print("\nreservation and sessions (reservation.json, session_age.json)")
    _T5 = {r["trace"]: r for r in _rv["traces"]}
    assert all(_T5[t]["newsvendor_pct"] == _T5[t]["dead_last_pct"] and _T5[t]["parked_live_visible"] == 0 for t in PROD), \
        "the paper says the newsvendor rule parks exactly the dead blocks on production"
    claim("newsvendor mean future", f"the new blocks' mean future ({_T5['conversation']['mean_future_new']:.2f} and "
          f"{_T5['toolagent']['mean_future_new']:.2f} accesses)", "", "reservation")
    _rs5 = _rv["toys"]["tier"]["recovered_share"]
    assert _rs5 >= 0.5, "H5 registered: confirmed on toys (tier-only)"
    claim("newsvendor recovered share", f"closes {100*_rs5:.1f}\\% of the gap between that reference and the exhaustive search", "", "reservation")
    _S8 = {r["trace"]: r["captured_pct"] for r in _sa["rows"]}
    assert all(_S8[t]["block-old-last"] - _S8[t]["session-old-last"] < 3 for t in PROD), "H8 registered rejection"
    assert all(abs(_S8[t]["block-old-last"] - _S8[t]["session-old-last"]) < 1 for t in PROD), "the paper says under a point"
    claim("session vs block age", f"({_S8['conversation']['session-old-last']:.1f}\\% and {_S8['toolagent']['session-old-last']:.1f}\\% "
          f"against {_S8['conversation']['block-old-last']:.1f}\\% and {_S8['toolagent']['block-old-last']:.1f}\\%)", "", "session_age")
    _ag = {r["trace"]: r["captured_pct"] for r in load("age_rules.json")["rows"]}
    assert all(abs(_ag[t]["old-last"] - _S8[t]["block-old-last"]) < 0.01 for t in PROD), "two block-age rules disagree"

# The tie rule across tier capacities, its size in ms, and what it does to a ranker (V-A; notebook BI)
_tc = load("ties_by_capacity.json")
if _tc and _el and _ct:
    print("\nties by capacity (ties_by_capacity.json)")
    _R = [r for r in _tc["rows"] if r["trace"] in PROD]
    _base = {r["trace"]: r for r in _R if r["scale"] == 1.0}
    _ctr = {(r["trace"], r["actions"]): r for r in _ct["rows"]}
    assert all(_base[t]["captured_pct"]["dead-first"] == _ctr[(t, "tier")]["published_ceiling_pct"]
               and _base[t]["captured_pct"]["dead-last"] == _ctr[(t, "tier")]["dead_last_ceiling_pct"] for t in PROD), \
        "the capacity sweep at our capacities disagrees with ceiling_ties.json"
    _sw = [r["tie_rule_swing"] for r in _R]
    # the abstract's capacity conditions: one eight-GPU node (scale 0.4) and one GPU (the smallest scale)
    _node = {r["trace"]: r["captured_pct"] for r in _R if r["scale"] == 0.4}
    # the abstract says the two readings nearly meet at one GPU's worth; at one node the swing is still large
    assert all(_node[t]["dead-last"] - _node[t]["dead-first"] > 45 for t in PROD)
    # "two to three eight-GPU nodes": the pooled tier over the one-node tier
    _nodes = [_base[t]["gpu_slots"] / r["gpu_slots"] for t in PROD for r in _R if r["scale"] == 0.4 and r["trace"] == t]
    assert all(2 < x < 3 for x in _nodes), _nodes
    claim("pooled tier in nodes", "a fast tier of two to three eight-GPU nodes", [round(x, 2) for x in _nodes],
          "ties_by_capacity")
    assert all(r["captured_pct"]["seen-once-last"] == 0 for r in _R if r["scale"] == min(_tc["config"]["scales"])), \
        "abstract and intro: the seen-once rule recovers nothing at one GPU's worth"
    claim("tie-rule swing across capacities", f"the three bounded tiers move the reference by {min(_sw):.0f}--{max(_sw):.0f} points",
          "", "ties_by_capacity")
    _small = [r for r in _R if r["scale"] == min(_tc["config"]["scales"])]
    assert all(r["tie_rule_swing"] == min(x["tie_rule_swing"] for x in _R if x["trace"] == r["trace"]) for r in _small), \
        "the paper says the swing is smallest at the smallest tiers"
    _dl = sorted(r["captured_pct"]["dead-last"] for r in _small)
    claim("dead-last at the smallest tiers", f"reaches only {_dl[0]:.0f}--{_dl[-1]:.0f}\\%", "", "ties_by_capacity")
    _one = {r["trace"]: r for r in _small}
    claim("one GPU's worth of slots", f"At a twentieth, {_one['conversation']['gpu_slots']} and "
          f"{_one['toolagent']['gpu_slots']} slots", "", "ties_by_capacity")
    _node = {r["trace"]: r for r in _R if r["scale"] == 0.4}
    _th = lambda n: f"{n:,}".replace(",", "{,}")                                    # noqa: E731
    claim("eight-GPU node", f"At two fifths, {_th(_node['conversation']['gpu_slots'])} and "
          f"{_th(_node['toolagent']['gpu_slots'])} slots, about one eight-GPU node's\nworth of KV, "
          f"it is still {_node['conversation']['tie_rule_swing']:.1f} and {_node['toolagent']['tie_rule_swing']:.1f} points",
          "", "ties_by_capacity")
    assert all(_node[t]["deadness_vs_futures_gap"] == 0 for t in PROD), "the paper says deadness still equals every future"
    claim("swing and gap at one GPU", f"the swing is {_one['conversation']['tie_rule_swing']:.1f} and "
          f"{_one['toolagent']['tie_rule_swing']:.1f} points", "", "ties_by_capacity")
    claim("deadness short of futures at one GPU", f"knowing deadness falls "
          f"{_one['conversation']['deadness_vs_futures_gap']:.1f} and {_one['toolagent']['deadness_vs_futures_gap']:.1f} "
          "points short", "", "ties_by_capacity")
    assert min(_tc["config"]["scales"]) == 0.05, "the paper calls the smallest scale a twentieth"
    _syn = [r["tie_rule_swing"] for r in _tc["rows"] if r["trace"] == "synthetic"]
    claim("synthetic swing across capacities", f"({min(_syn):.0f}--{max(_syn):.0f} points on the synthetic\ncontrol)", "", "ties_by_capacity")
    _ms = {t: _base[t]["oracle_advantage_ms_per_request"] for t in PROD}
    claim("oracle advantage in ms", f"{_ms['conversation']:.1f} and {_ms['toolagent']:.1f}\\,ms of block reads per",
          "", "ties_by_capacity")
    _msw = {t: _ms[t] * _base[t]["tie_rule_swing"] / 100 for t in PROD}
    claim("tie rule in ms", f"by {_msw['conversation']:.1f} and {_msw['toolagent']:.1f}\\,ms per request", "",
          "ties_by_capacity")
    _q = {r["trace"]: r["captured_pct"]["seen-once-last"] for r in _R if r["scale"] == 0.25}
    claim("seen-once at a quarter", f"captures {_q['conversation']:.1f}\\% and {_q['toolagent']:.1f}\\% on\nthe production",
          "", "ties_by_capacity")
    assert all(abs(r["captured_pct"]["seen-once-last"]) < 0.05 for r in _R if r["scale"] == 0.1), "the paper says nothing at a tenth"
    # where knowing deadness equals knowing every visible future (notebook BJ)
    _b1 = {r["trace"]: r for r in _R if r["scale"] == 1.0}
    _pool = _b1["conversation"]["gpu_slots"] * 64 * 2**20 / 2**40
    claim("GPU pool at the timed block size", f"would be a {_pool:.1f}\\,TiB pool", "", "ties_by_capacity")
    claim("live visible vs GPU slots", f"the {_b1['conversation']['live_visible']:,}".replace(",", "{,}")
          + f" and {_b1['toolagent']['live_visible']:,}".replace(",", "{,}") + " live visible blocks fit in the GPU tier's "
          + f"{_b1['conversation']['gpu_slots']:,}".replace(",", "{,}") + " and "
          + f"{_b1['toolagent']['gpu_slots']:,}".replace(",", "{,}") + " slots", "", "ties_by_capacity")
    assert all(r["deadness_vs_futures_gap"] == 0 for r in _R if r["live_visible"] <= r["gpu_slots"])
    _over = [r for r in _R if r["live_visible"] > r["gpu_slots"]]
    assert 7.5 < max(r["live_visible"] / r["gpu_slots"] for r in _over) < 8.5, "the paper says up to eight times"
    claim("deadness gap past the boundary", f"opens a gap of at most {max(r['deadness_vs_futures_gap'] for r in _over):.1f} points",
          "", "ties_by_capacity")
    _sy = [r for r in _tc["rows"] if r["trace"] == "synthetic"]
    _rat = [r["live_visible"] / r["gpu_slots"] for r in _sy]
    claim("synthetic live/GPU and gap", f"with {min(_rat):.1f}--{max(_rat):.0f} times as many, ranking the live\nblocks is worth "
          f"{min(r['deadness_vs_futures_gap'] for r in _sy):.0f}--{max(r['deadness_vs_futures_gap'] for r in _sy):.0f} points",
          "", "ties_by_capacity")
    # A ranker against each reference (all actions, where the ladder was trained)
    _lad = {(r["eval"], r["rung"]): r for r in load("capacity_ladder_fixed.json")["results"]}
    _ela = {r["trace"]: r["captured_pct"] for r in _el["rows"] if r["split"] == 0.5 and r["actions"] == "all"}
    _mlp = {t: _lad[(t, "mlp")]["captured_pct"] for t in PROD}
    assert all(abs(_lad[(t, "ceiling")]["captured_pct"] - _ela[t]["visible-dead-first"]) < 0.01 for t in PROD), \
        "the ladder's reference is not the dead-first one"
    _vs = {t: 100 * _mlp[t] / _ela[t]["visible-dead-last"] for t in PROD}
    assert all(_lad[(t, "mlp")]["captured_of_attainable_pct"] > 50 for t in PROD), "the paper says more than half"
    assert all(1 / 7.5 < _vs[t] / 100 < 1 / 5 for t in PROD), "the paper says about a sixth"
    assert all(0.3 <= _mlp[t] / _ela[t]["seen-once-last"] <= 0.5 for t in PROD), "the paper says a third to a half"

# One physical ledger for static and online policies; prices by path (V-A, V-D; notebook BJ)
_pl = load("physical_ledger.json")
if _pl:
    print("\nphysical ledger (physical_ledger.json)")
    _P = {r["trace"]: r for r in _pl["rows"]}
    _band = lambda pol: [x for t in PROD for L in _pl["config"]["ledgers"] for x in _P[t]["physical_share_in_band"][L][pol]]
    _so, _lr, _sh, _or = _band("seen-once"), _band("lru"), _band("second-hit"), _band("oracle")
    assert max(_so) < 0 and max(_lr) < 0 and max(_sh) < 0, "the paper says every one loses in the band"
    claim("seen-once realized", f"the seen-once rule loses {-max(_so):.0f}--{-min(_so):.0f}\\% against", "", "physical_ledger")
    claim("LRU physical", f"LRU still loses {-max(_lr):.0f}--{-min(_lr):.0f}\\% on the production traces", "", "physical_ledger")
    claim("second-hit physical", f"the second hit {-max(_sh):.0f}--{-min(_sh):.0f}\\%", "", "physical_ledger")
    claim("oracle physical", f"keeps at most {max(_or):.0f}\\% of its advantage", "", "physical_ledger")
    _wt = {t: _P[t]["grid"]["write-through"]["lru"]["0.75/0.0"] for t in PROD}
    claim("LRU with remote free", f"LRU gains {_wt['conversation']:.1f}\\% and {_wt['toolagent']:.1f}\\% under write-through",
          "", "physical_ledger")
    _be = [v for t in PROD for k, v in _P[t]["alpha_U_break_even"].items() if k.split("|")[1] == "lru"]
    _lo = [_P[t]["alpha_U_break_even"][f"{L}|lru|0.75"] for t in PROD for L in ("exclusive", "retained", "write-through")]
    assert all(v["pays"] == "below" for v in _lo)
    claim("remote break-even", f"costs more than {min(v['alpha_U'] for v in _lo):.2f}--{max(v['alpha_U'] for v in _lo):.2f} "
          "of read-plus-write", "", "physical_ledger")
    assert max(v["alpha_U"] for v in _lo) < 0.25, "the paper says under a quarter"
    assert all(_P[t]["alpha_U_break_even"][f"reread|lru|0.75"]["pays"] == "never" for t in PROD)
    assert all(_P[t]["alpha_U_break_even"][f"{L}|lru|1.87"]["pays"] == "never" for t in PROD for L in _pl["config"]["ledgers"])
    assert all(_P[t]["alpha_U_break_even"][f"{L}|second-hit|{a}"]["pays"] == "never" for t in PROD
               for L in _pl["config"]["ledgers"] for a in (0.75, 1.87))

# Ski rental (H3) and predicting the break-even price (H4) (V-D; notebook BG)
_sk = load("ski_rental.json")
if _sk:
    print("\nski rental (ski_rental.json)")
    _T = _sk["traces"]
    _o = {t: _T[t]["break_even_observed"] for t in PROD}
    claim("ski break-even", f"breaks even at {_o['conversation']['ski']:.2f} and\n{_o['toolagent']['ski']:.2f} of the "
          f"read-plus-write price, the highest\nof any policy we replayed (LRU: {_o['conversation']['lru']:.2f} and "
          f"{_o['toolagent']['lru']:.2f})", "", "ski_rental")
    _lo = min(_T[t]["ski_min_in_band"] for t in PROD)
    _hi = max(_T[t]["ski_max_in_band"] for t in PROD)
    assert _hi < -5, "H3 registered rejection: below -5% at every price in the band"
    claim("ski in band", f"it loses {-_hi:.1f}--{-_lo:.1f}\\%", "", "ski_rental")
    _m = {t: _T[t]["ski_moves_at_alpha_1"] for t in PROD}
    claim("cascade per promotion", f"forces {_m['conversation']['demotions_per_promotion']:.2f} and "
          f"{_m['toolagent']['demotions_per_promotion']:.2f} demotions on average, "
          f"{100*_m['conversation']['demotion_share_of_move_cost']:.0f}\\% of\nits move cost", "", "ski_rental")
    assert round(100 * _m["toolagent"]["demotion_share_of_move_cost"]) == round(100 * _m["conversation"]["demotion_share_of_move_cost"])
    _clo = min(_T[t]["ski_cascade_min_in_band"] for t in PROD)
    _chi = max(_T[t]["ski_cascade_max_in_band"] for t in PROD)
    assert _chi < 0, "the paper says counting the cascade does not reach zero"
    claim("cascade-aware ski in band", f"cuts the loss to {-_chi:.1f}--{-_clo:.1f}\\% but not to zero", "", "ski_rental")

# Prefix validity of independent-block billing (III; notebook BD)
_pv = load("prefix_validity.json")
if _pv:
    _t = _pv["traces"]
    assert all(v["positions_with_another_predecessor"] == 0 for v in _t.values()), "hash chains broken"
    assert all(r[p]["unusable_share_of_hits"] == 0.0 for v in _t.values() for r in v["rows"] for p in ("lru", "belady")), \
        "a hit whose prefix missed"
    claim("hash-chain positions", "without exception among " + " and ".join(
        f"{_t[x]['n_positions']:,}".replace(",", "{,}") for x in ("conversation", "toolagent")) + " block positions",
        "", "prefix_validity")

# Serving stack and the measured latency table (V-E; notebook BE)
_sv, _mt = load("serving_tiers_a100.json"), load("measured_table.json")
if _sv and _mt:
    print("\nserving stack (serving_tiers_a100.json, measured_table.json)")
    _s = _sv["summary"]
    _t, _pb = _s["ttft_median_ms"], _s["per_512_token_block"]
    for _L, _lab in (("512", "512"), ("2048", "2,048"), ("8192", "8,192")):
        _r = _t[_L]
        claim(f"serving TTFT row {_L}", f"{_lab} & {_r['recompute']:.1f} & {_r['gpu']:.1f} & {_r['cpu']:.1f} & "
              f"{_r['disk_cold']:.1f} \\\\", "", "serving_tiers_a100")
    claim("serving per-block costs", f"loading from host memory costs {_pb['cpu_load_ms']:.2f}\\,ms and storing there "
          f"{_pb['cpu_store_ms']:.2f}\\,ms;\nrecomputing costs {_pb['recompute_ms']:.1f}\\,ms; loading from the cold disk costs "
          f"{_pb['disk_cold_load_ms']:.1f}\\,ms", "", "serving_tiers_a100")
    assert _pb["disk_cold_load_ms"] > _pb["recompute_ms"], "the paper says a cold disk load costs more than recomputing"
    assert all(_t[L]["disk_cold"] > _t[L]["recompute"] for L in ("512", "2048", "8192")), \
        "the paper says a cold disk tier does not pay against recomputation at any prefix length tried"
    _assist = _t["8192"]["disk_cold"] / _t["8192"]["disk_cache_assisted"]
    assert 1.7 < _assist < 2.5, f"the paper says the cache-assisted run was about twice as fast ({_assist:.2f})"
    _g = (_t["8192"]["gpu"] - _t["512"]["gpu"]) / 15
    _h = _g + _pb["cpu_load_ms"]
    claim("serving move price multiple", f"costs {_pb['cpu_store_ms'] / (_g + _h):.2f} of the read-plus-write\nprice",
          "", "serving_tiers_a100")
    claim("serving GPU:host ratio", f"about 1:{_h / _g:.0f}.", "", "serving_tiers_a100")
    _m = [r for r in _mt["rows"] if r["table"] != "declared"]
    def _rg(f, nd=1):
        v = [f(r) for r in _m]
        return f"{min(v):.{nd}f}--{max(v):.{nd}f}"
    claim("measured table: references", f"moves from {_rg(lambda r: r['ladder_pct']['dead-first'])}\\% with dead blocks first to "
          f"{_rg(lambda r: r['ladder_pct']['dead-last'])}\\% with them last", "", "measured_table")
    claim("measured table: seen-once", f"the seen-once rule captures\n{_rg(lambda r: r['ladder_pct']['seen-once-last'])}\\%",
          "", "measured_table")
    _lp = [r["lru_read_write_pct"] for r in _m]
    claim("measured table: LRU", f"LRU, at {_rg(lambda r: r['lru_free_pct'])}\\% with free moves, falls to ${min(_lp):.1f}$\\% to "
          f"${max(_lp):.1f}$\\% at the\nread-plus-write price and breaks even only below {_rg(lambda r: r['lru_alpha_0'], 2)} of it",
          "", "measured_table")
    assert max(r["lru_alpha_0"] for r in _m) < _pb["cpu_store_ms"] / (_g + _h), "LRU breaks even at the serving move price"
    # the declared-table rows must reproduce the evidence ladder and the reactive replay
    _dec = {r["trace"]: r for r in _mt["rows"] if r["table"] == "declared"}
    _rcx = {r["trace"]: r["reactive"] for r in load("reactive_cost.json")["rows"]}
    for _tr in PROD:
        assert abs(_dec[_tr]["ladder_pct"]["dead-last"] - L(_tr, "visible-dead-last", "tier")) < 0.01, _tr
        assert abs(_dec[_tr]["lru_free_pct"] - _rcx[_tr]["lru"]["zero"]) < 0.01, _tr

# Arrival-time conventions (V-C): tie shift and order spread from the order/magnitude arms.
d = load("arrival_admission.json")
_to = load("tier_only.json")
if d and _to:
    RES = {"all": d["results"], "tier": _to["arrival_admission"]["results"]}

    def cap(acts, tie, t, arm):
        return [r["captured_pct"] for r in RES[acts] if r["trace"] == t and r.get("tie") == tie
                and r["arm"] == arm][0]
    ORDER = ("order-arrival", "order-learned", "order-shuffled")
    CFG = [(a, tie) for a in ("all", "tier") for tie in ("new-behind", "new-ahead")]
    shift = [cap(a, "new-ahead", t, x) - cap(a, "new-behind", t, x) for a in ("all", "tier")
             for t in PROD for x in ORDER]
    claim("tie shift", f"by {min(shift):.0f}--{max(shift):.0f} points", "", "ahead - behind")
    spread = max(max(cap(a, tie, t, x) for x in ORDER) - min(cap(a, tie, t, x) for x in ORDER)
                 for a, tie in CFG for t in PROD)
    claim("order spread", f"at most {spread:.1f}", "", "max-min of order arms")

# External: the estimated prior on Alibaba's traces, tier-only, absolute (notebook AU)
_bH = load("bailian_hazard_birthx.json")
if _bH:
    _bt = {r["trace"]: r["captured_pct"] for r in _bH["rows"]
           if r["actions"] == "tier_only" and r["arm"] == "hazard-new" and r["tie"] == "new-behind"}
    claim("external prior, tier-only", f"it captures {_bt['traceA']:.1f}\\%, {_bt['traceB']:.1f}\\% and "
          f"{_bt['coder']:.1f}\\% on three\nand {f1(_bt['thinking'])}\\% on the fourth (thinking)", "", "bailian hazard")

# Online replay, measured price, ledgers (V-D; notebook AT H6, AV, AX, AY)
if True:
    _oa = load("online_admission.json")
    if _oa:
        prod_oa = [r for r in _oa["rows"] if r["trace"] in PROD and r["arm"] != "arrival-ceiling"]
        free = max(r["online_captured_pct"] for r in prod_oa if r["migration_cost_model"] == "zero")
        priced = max(r["online_captured_pct"] for r in prod_oa if r["migration_cost_model"] == "read+write")
        assert priced <= 0.0 + 1e-9, "the paper says no arm beats the heuristic once a move costs a read and a write"
        claim("online, free migration", f"arrival-time policies capture up to {free:.1f}\\%", "", "online_admission")
        _h70 = {r["trace"]: r["alpha_at_70pct_of_static"] for r in _oa["rows"] if r["trace"] in PROD
                and r["arm"] == "hazard-new" and r["policy"] == "onestep" and r["migration_cost_model"] == "read+write"
                and r["tie"] == "new-behind"}
        claim("hazard break-even", f"at most {100*_h70['conversation']:.1f}\\% and {100*_h70['toolagent']:.1f}\\% of that price",
              "", "alpha_at_70pct_of_static")
        _hzon = [r["online_captured_pct"] for r in _oa["rows"] if r["trace"] in PROD and r["arm"] == "hazard-new"
                 and r["migration_cost_model"] == "read+write"]
        assert max(_hzon) <= 1e-9, "the paper says the hazard arm does not beat the heuristic with priced moves"
    # Measured migration price (§AX): one A100 PCIe Gen4 host; raw runs in tier_costs_a100.json
    _mm = load("measured_migration.json")
    if _mm:
        _rows = {r["migration"]: r for r in _mm["rows"]}
        _gc = [x for mt in ("gpu->cpu", "cpu->gpu") for k in ("alpha_sync_range", "alpha_async_range")
               for x in _rows[mt][k]]
        _dk = [x for k in ("alpha_sync_range", "alpha_async_range") for x in _rows["cpu->disk"][k]]
        claim("measured GPU<->CPU move price", f"costs {min(_gc):.2f}--{max(_gc):.2f} times the read-plus-write price",
              "", "measured_migration")
        claim("measured demotion to disk", f"costs {min(_dk):.2f}--{max(_dk):.2f} times", "", "measured_migration")
        _x = min(_gc + _dk) / max(_mm["hazard_break_even_alpha70"].values())
        claim("measured price over break-even", f"at least {int(_x)} times that 70\\% threshold", "",
              "measured_migration")
        claim("measured run count", f"{['', 'one', 'two', 'three', 'four', 'five', 'six'][_mm['config']['n_runs']]} runs",
              "", "measured_migration")
        _r = _mm["read_ms"]
        claim("measured GPU:CPU latency ratio", f"host measures 1:{_r['cpu'] / _r['gpu']:.0f}", "", "measured_migration")
        assert _mm["hazard_break_even_alpha70"] == {t: r for t, r in _h70.items()}, \
            "measured_migration.json was built against a different online_admission.json"
    # Migration ledgers (§AY): the online conclusion under four ways to bill a move
    _ml = load("migration_ledger.json")
    if _ml:
        _LED = ("reread", "exclusive", "retained", "write-through")
        _pr = [r for r in _ml["rows"] if r["trace"] in PROD]
        _lru = [r["policies"]["lru"]["ledgers"][l]["captured_pct"] for r in _pr for l in _LED]
        claim("LRU across ledgers", f"leaves LRU at ${min(_lru):.1f}$\\% to ${max(_lru):.1f}$\\%", "",
              "migration_ledger")
        _a0 = [v["ledgers"][l]["alpha_0"] for r in _pr for v in r["policies"].values() for l in _LED
               if v["ledgers"][l]["alpha_0"] is not None]
        assert not _sk or max(_o[t]["ski"] for t in PROD) >= max(_a0), "ski rental: the highest break-even"
        claim("max break-even multiple, production", f"more than {max(_a0):.2f} of the\nread-plus-write price", "",
              "migration_ledger")
        if _mm:
            assert max(_a0) < min(_gc + _dk), "a production policy breaks even inside the measured price range"
        if _mm and _sk:
            _sko = max(_sk["traces"][t]["break_even_observed"]["ski"] for t in PROD)
            # the sentence was cut for space (notebook BN); its premise stays asserted
            assert _sko < min(_gc) / 2
            _x2 = min(_gc) / max(max(_a0), _sko)
            claim("measured price over any break-even, intro",
                  f"at least {_x2:.1f} times the price at which any policy that moves", "",
                  "measured_migration + migration_ledger + ski_rental")
        _pos = [(r["trace"], p, l, v["ledgers"][l]["captured_pct"]) for r in _ml["rows"]
                for p, v in r["policies"].items() for l in _LED if v["ledgers"][l]["captured_pct"] > 0]
        assert {(t, p) for t, p, _, _ in _pos} == {("synthetic", "second-hit")}, f"positive rows changed: {_pos}"
        _sh = {l: x for _, _, l, x in _pos}
        claim("synthetic second-hit, copy-keeping ledgers",
              f"ledgers ({_sh['retained']:.1f}\\% and {_sh['write-through']:.1f}\\%)", "", "migration_ledger")
    _rcst = load("reactive_cost.json")
    if _rcst:
        _rr = {r["trace"]: r["reactive"] for r in _rcst["rows"]}
        _lz = [_rr[t]["lru"]["zero"] for t in PROD]
        claim("LRU on the cost metric, free", f"captures {_lz[0]:.1f}\\% and {_lz[1]:.1f}\\%", "", "reactive_cost")
        claim("second-hit on the cost metric", f"captures\n${_rr['conversation']['second-hit']['zero']:.1f}$\\% and "
              f"${_rr['toolagent']['second-hit']['zero']:.1f}$\\%", "", "reactive_cost")
        claim("LRU priced", f"LRU falls to ${_rr['conversation']['lru']['read+write']:.1f}$\\% and\n"
              f"${_rr['toolagent']['lru']['read+write']:.1f}$\\%", "", "reactive_cost")
        assert all(_rr[t]["none"]["zero"] == 0.0 for t in _rr), "the replay no longer reproduces the heuristic"
        assert min(_lz) > free, "the paper says LRU beats every online arrival arm with free moves"
        # "none of the policies we replay that move blocks beats the static frequency heuristic" once a
        # move costs one read plus one write: every replayed arm, policy and tie, and both reactive policies
        _priced = [r["online_captured_pct"] for r in _oa["rows"] if r["trace"] in PROD
                   and r["migration_cost_model"] == "read+write"]
        _priced += [_rr[t][pol]["read+write"] for t in PROD for pol in ("lru", "second-hit")]
        assert max(_priced) <= 1e-9, f"a replayed policy beats the heuristic with priced moves ({max(_priced)})"

# Table 2 (audit pass 2026-10-19): every cell from a producer.
_ss = load("source_stats.json")
_sm = load("sampling_study.json")
_hb = load("headroom_by_length.json")
if _ss and _sm and _hb:
    print("\nworkload statistics (source_stats.json, headroom_by_length.json); Table 2 folded into section 4")
    mc = _ss["mooncake"]
    claim("one-time share", f"production traces {100*mc['conversation']['one_time_frac']:.1f} and "
          f"{100*mc['toolagent']['one_time_frac']:.1f}\\% of blocks are touched exactly once", "", "source_stats")
    claim("mean reuse and blocks per request", f"a block is read {mc['conversation']['mean_reuse']:.1f} and "
          f"{mc['toolagent']['mean_reuse']:.1f} times on\naverage, a request reads {mc['conversation']['blocks_per_request']:.0f} "
          f"and {mc['toolagent']['blocks_per_request']:.0f} blocks", "", "source_stats")
    full = {r["trace"]: r["headroom_pct"] for r in _hb["rows"] if r["full_trace"]}
    _to = load("tier_only.json")["reachable_ceiling"]["traces"]
    _hr = [100 * (_to[t]["rows"][0]["reference_cost"] - _to[t]["rows"][0]["oracle_cost"]) / _to[t]["rows"][0]["reference_cost"]
           for t in ("conversation", "toolagent")]
    claim("headroom pair, tier-only", f"the hindsight oracle saves {_hr[0]:.1f}\\% and {_hr[1]:.1f}\\% of the\n"
          "frequency heuristic's post-split cost", "", "tier_only")
    _otf = [100 * _ss["mooncake"][t]["one_time_frac"] for t in ("conversation", "toolagent")]
    claim("reaction: whole-trace singletons", f"But {_otf[0]:.1f}\\% and {_otf[1]:.1f}\\% of the blocks in these traces "
          "are accessed only once in the whole trace", "", "source_stats")

# Table 3's left column (retracted sorted-prefix runs, the record of the reversal): every cell from
# an artifact. "+87%" at 70 was the classifier variant beside regression values; "-9%" at 100 had no
# shipped artifact (2026-10-19 second pass).
# Table 3 (sorted-prefix kv-cache-tester runs) and the kv-cache-tester eviction-signal inversion were cut
# from the paper on 2026-11-24 (notebook BN); their artifacts remain in experiments/.

# --- the retracted claims must not reappear ----------------------------------------
RETRACTED = [
    (r"[+0.8\%, +2.9\%]", "the decoupling interval, normalized against an unreachable oracle"),
    ("$\\pm126$ points", "the z-based interval on four draws"),
    ("486--667", "required n computed at an uncorrected alpha, missing the third budget"),
]
for needle, why in RETRACTED:
    if re.sub(r"\s+", " ", needle) in TEX and "earlier revision" not in TEX and \
            "retract" not in TEX.lower():
        failures.append(f"retracted claim {needle!r} reappeared ({why})")

# --- LRB reported as a band ---------------------------------------------------------
# §5.5's mechanism explanation rests on these, and until §AK nothing asserted them -- so the
# paper quoted an artifact that had been moved to superseded/ for being produced by the broken
# implementation. The figures were right for that artifact and wrong for the current one.
d = load("lrb_sweep.json")
if d:
    print("\nLRB censoring sweep (experiments/lrb_sweep.json)")
    def _band(w):
        v = [r["censored_frac"] * 100 for tr in d["traces"].values() for r in tr["rows"]
             if r["memory_window"] == w]
        return min(v), max(v)
    lo, hi = _band(50_000)
    claim("censored share, default window", f"{lo:.0f}--{hi:.0f}\\%", "83--88\\%",
          "censored_frac @ 50k")
    lo, hi = _band(10_000)
    claim("censored share, short window", f"{lo:.0f}--{hi:.0f}\\%", "88--91\\%",
          "censored_frac @ 10k")
    # the repaired sweep, quoted in V-F; it must stay below ARC at every setting
    _sw = d["traces"]
    for _t in ("conversation", "toolagent"):
        assert all(r["over_belady"] < _sw[_t]["arc_over_belady"] for r in _sw[_t]["rows"]), _t
    claim("repaired LRB sweep vs ARC",
          f"spans {100*_sw['conversation']['lrb_min_over_belady']:.1f}--{100*_sw['conversation']['lrb_max_over_belady']:.1f}\\% of Belady on\n"
          f"conversation and {100*_sw['toolagent']['lrb_min_over_belady']:.1f}--{100*_sw['toolagent']['lrb_max_over_belady']:.1f}\\% on toolagent, below ARC's "
          f"{100*_sw['conversation']['arc_over_belady']:.1f}\\% and {100*_sw['toolagent']['arc_over_belady']:.1f}\\% at every setting", "", "lrb_sweep")

d = load("lrb_retraction.json")
if d:
    print("\nLRB band (experiments/lrb_retraction.json)")
    # ARC from the reactive artifact's raw hit rates, the same source as the reactive table:
    # lrb_retraction.json stores ARC/Belady pre-rounded to 4 places, so 0.96253 became 0.9625
    # and printed as 96.2 here and 96.3 there -- one quantity, two values (2026-10-19 pass).
    _rx = load("reactive_real_full_lrb.json")
    _arc = {(t, r["cache_frac"]): r["arc"] / r["belady"]
            for t, v in _rx["traces"].items() for r in v["rows"]}
    for r in d["rows"]:
        lo = min(r["lrb_repair_all_history"], r["lrb_repair_sliding_window"])
        hi = max(r["lrb_repair_all_history"], r["lrb_repair_sliding_window"])
        # The stored ratio was rounded once, the hit rates twice; they may differ by the component
        # rounding (<2e-4), never by more.
        assert abs(_arc[(r["trace"], r["cache_frac"])] - r["arc"]) < 2e-4, "two ARC sources disagree"
        row = f"{100*lo:.1f}--{100*hi:.1f} & {100*_arc[(r['trace'], r['cache_frac'])]:.1f}"
        claim(f"{r['trace']} {r['cache_frac']:.0%} LRB band", row, row, "lrb repairs")
    assert all(x["below_arc_under_all_repairs"] for x in d["rows"]), (
        "LRB is no longer below ARC everywhere; the paper's only surviving LRB claim is void")
    # The band's WIDTH and the reimplementation gap are two different quantities, and a draft
    # compressed them into one wrong number that every row-level check above still passed.
    widest = max(100 * abs(r["lrb_repair_all_history"] - r["lrb_repair_sliding_window"])
                 for r in d["rows"])
    claim("widest disagreement between the two repairs", f"{widest:.1f} points",
          "2.1 points", "lrb_repair_* spread")
    # LRB's own randomness at the tightest tier (notebook BJ): the registered "all eight" criterion fails
    _ls = load("lrb_seeds.json")
    if _ls:
        _rows = _ls["rows"]
        _cross = [r for r in _rows if r["seeds_at_or_above_arc"] > 0]
        assert len(_cross) == 3 and max(r["seeds_at_or_above_arc"] for r in _rows) == 2, "the paper says one or two in three pairs"
        assert all(r["lrb_by_seed"][0] == d_r for r in _rows for d_r in
                   [[x for x in d["rows"] if x["trace"] == r["trace"] and x["cache_frac"] == r["cache_frac"]][0][
                       "lrb_repair_" + r["repair"]]]), "seed 0 does not reproduce lrb_retraction.json"
        claim("LRB seeds past ARC", f"by at most {100*max(r['max'] - r['arc'] for r in _cross):.1f}\npoints of Belady", "",
              "lrb_seeds")
        claim("LRB seed spread", f"over up to {100*max(r['max'] - r['min'] for r in _rows if r['trace'] == 'conversation'):.1f} "
              "points on conversation", "", "lrb_seeds")
        _mg = {(r["trace"], r["cache_frac"]): 100 * (_arc[(r["trace"], r["cache_frac"])]
               - max(r["lrb_repair_all_history"], r["lrb_repair_sliding_window"])) for r in d["rows"] if r["cache_frac"] != 0.02}
        _big = sorted(v for v in _mg.values() if v >= 9)
        assert len(_big) == 5 and min(_mg.values()) < max(r["max"] - r["min"] for r in _rows) * 100
        claim("LRB margins elsewhere", f"by 9 points or more at five\nof the other six", "", "lrb_retraction")
        # as a reader computes it from the table's one-decimal entries
        _mgt = min(round(100 * _arc[(r["trace"], r["cache_frac"])], 1)
                   - round(100 * max(r["lrb_repair_all_history"], r["lrb_repair_sliding_window"]), 1)
                   for r in d["rows"] if r["cache_frac"] != 0.02)
        claim("LRB smallest margin", f"the margin is {_mgt:.1f}\npoints", "", "lrb_retraction")
    # The "17-point reimplementation gap" assertion that stood here was removed in §AO: its
    # source was a repair produced by an AI agent in an internal review simulation, whose code is
    # not part of this artifact. A number nobody can regenerate is not one the checker should
    # certify, and the paper no longer states it.

# Modern one-hit-wonder baselines (V-E; notebook BB): never above the best pure rule.
_mb, _rx2 = load("modern_baselines.json"), load("reactive_real_full_lrb.json")
if _mb and _rx2:
    print("\nmodern baselines (experiments/modern_baselines.json)")
    _gaps, _closest = [], None
    for _t in ("conversation", "toolagent"):
        for _m, _r in zip(_mb["traces"][_t]["rows"], _rx2["traces"][_t]["rows"]):
            assert _m["cache_frac"] == _r["cache_frac"] and abs(_m["belady"] - _r["belady"]) < 1e-4, "two Beladys"
            _pure = max(_r["lru"], _r["h2o"], _r["static"]) / _r["belady"]
            _best = max(_m[k + "_over_belady"] for k in ("s3fifo", "sieve", "wtinylfu"))
            _gaps.append(100 * (_pure - _best))
            if _closest is None or _pure - _best < _closest[0]:
                _closest = (_pure - _best, max(("s3fifo", "sieve", "wtinylfu"), key=lambda k: _m[k + "_over_belady"]),
                            _m["cache_frac"])
    assert min(_gaps) > 0, "a modern baseline beat the best pure rule"
    for _t in ("conversation", "toolagent"):
        _m0 = min(_mb["traces"][_t]["rows"], key=lambda r: r["cache_frac"])
        assert all(_m0[k + "_over_belady"] > max(_m0["lru_over_belady"], _m0["arc_over_belady"]) for k in ("s3fifo", "wtinylfu")), \
            "the paper says S3-FIFO and W-TinyLFU beat LRU and ARC at the tightest tier"
    assert _closest[1] == "wtinylfu" and _closest[2] == min(r["cache_frac"] for r in _mb["traces"]["toolagent"]["rows"])
    claim("modern baselines below best pure", f"by {min(_gaps):.1f} to {max(_gaps):.1f} points of Belady", "",
          "modern_baselines")

# --- a published evaluator and its matching rule (section 5.10; notebook BK) --------------------------------
_wc = load("write_contract_a6000.json")
if _wc:
    print("\nstore admission inside a serving stack (write_contract_a6000.json)")
    _ws = _wc["summary"]
    _W = {(r["stage"], r["connector"], r["policy"], r["speed"]): r for r in _ws["rows"]}
    _p50 = lambda st, c, p, s: _W[(st, c, p, s)]["p50_ms"]                              # noqa: E731
    _ms = lambda v: f"{v:,.0f}"                                                       # noqa: E731
    S1, S2, S2b = "stage1_cpu40", "stage2_cpu120", "stage2_cpu40"
    assert all(_ws["checks"].values()), f"a registered prediction or a stated premise failed: {_ws['checks']}"
    assert _p50(S1, "lmcache", "store-all", 0.35) > _p50(S1, "none", "store-all", 0.35), \
        "the paper says storing everything through the blocking path is above no connector at all"
    _up = 100 * (_p50(S1, "lmcache", "store-all", 0.35) / _p50(S1, "lmcache", "store-none", 0.35) - 1)
    _down = 100 * (1 - _p50(S1, "offload", "store-all", 0.35) / _p50(S1, "offload", "store-none", 0.35))
    _rb_early = _ws["robust"]
    _sm_early = lambda v: f"${v:.1f}$" if v < 0 else f"{v:.1f}"                        # noqa: E731
    _upp = _ws["pooled"]["all_vs_none/traceA1200/40/lmcache@0.35"]["pct"]
    _uoff = _ws["pooled"]["all_vs_none/traceA1200/40/offload@0.35"]["pct"]
    # means beside the medians (pooled over each cell's runs)
    def _cm(wl, gb, conn, pol):
        c = [x for x in _ws["cells"] if (x["workload"], x["host_gb"], x["connector"], x["policy"], x["speed"])
             == (wl, gb, conn, pol, 0.35)]
        assert len(c) == 1 and c[0]["runs"] == 5, (wl, gb, conn, pol)
        return sum(c[0]["mean_ms"]) / 5
    _mb = 100 * (_cm("traceA1200", 40, "lmcache", "store-all") / _cm("traceA1200", 40, "lmcache", "store-none") - 1)
    _ma = 100 * (_cm("traceA1200", 40, "offload", "store-all") / _cm("traceA1200", 40, "offload", "store-none") - 1)
    _mo = 100 * (1 - _cm("traceA600", 120, "lmcache", "oracle") / _cm("traceA600", 120, "lmcache", "store-all"))
    claim("store-all vs none, by the mean", f"({_mb:.1f}\\% and ${_ma:.1f}$\\% by the mean)", "", "write_contract_a6000")
    claim("oracle gain, by the mean", f"(the mean by {_mo:.1f}\\%)", "", "write_contract_a6000")
    # what the paper discloses about the shared host's runs
    _er = [x["errors"] for x in _wc["runs"].values() if x["errors"]]
    assert max(_er) <= 3
    claim("runs with lost requests", f"{len(_er)} of the {len(_wc['runs'])} runs kept lost one to three requests, and "
          f"eight more died at start-up", "", "write_contract_a6000")
    assert len(_wc["failed_runs"]) == 8
    # "within the spread of repeated runs": the pooled change is smaller than either rule's range over its five runs
    _sp = [c["p50_ms"] for c in _ws["cells"] if c["workload"] == "traceA1200" and c["host_gb"] == 40
           and c["speed"] == 0.35 and c["connector"] == "offload" and c["policy"] in ("store-all", "store-none")]
    assert len(_sp) == 2 and all(len(v) == 5 for v in _sp)
    assert all(100 * (max(v) - min(v)) / (sum(v) / 5) > abs(_ws["pooled"]["all_vs_none/traceA1200/40/offload@0.35"]["pct"])
               for v in _sp), "the asynchronous change is not within the run-to-run spread"
    # Figure 1's panels are (a) matching, (b) write path, (c) tie rule; a reordering once left the letters behind
    claim("Figure 1 panel: write path in Section 3", "connector's write path (\\Cref{fig:conventions}b), and under load", "", "fig_conventions")
    claim("Figure 1 panel: write path in Section 6", "connector's write path (\\Cref{fig:conventions}b): LMCache", "", "fig_conventions")
    claim("Figure 1 panel: tie rule in Section 3", "will not be read again (\\Cref{fig:conventions}c)", "", "fig_conventions")
    _letters = re.findall(r"fig:conventions\}([a-c])", "".join(open(os.path.join(ROOT, "paper", "sections", f)).read()
                          for f in sorted(os.listdir(os.path.join(ROOT, "paper", "sections")))))
    assert sorted(_letters) == ["b", "b", "c"], f"an unchecked Figure 1 panel reference: {_letters}"
    claim("intro: the A6000's blocking rise", f"pays 31.4\\% there and {_upp:.1f}\\% on a second host", "", "write_contract_a6000")
    assert abs(_uoff) < 5
    _up2 = _ws["store_all_minus_store_none"]["lmcache@0.2"]["pct"]
    _nc = _p50(S1, "none", "store-all", 0.35)
    assert _down < _ws["replicates"]["rerun_moves_pct"][1], "the paper says the async difference is within the rerun spread"
    _bx = _ws["blocking_multiple_of_store_time"]
    claim("blocking multiples", f"pays {min(_bx['median@0.35']):.0f} to {max(_bx['median@0.35']):.0f} times as much near "
          f"saturation and {min(_bx['median@0.2']):.1f} to {max(_bx['median@0.2']):.1f} times at 0.2$\\times$", "",
          "write_contract_a6000")
    _runs = _wc["runs"]
    _share = lambda st, c, p, s: 100 * (lambda h: h["host_hit"] / h["tokens"])(           # noqa: E731
        _runs[f"{st}/{c}_{p}_x{s}"]["hits"])
    _st = lambda st, p, s: _W[(st, "lmcache", p, s)]["store_ms_per_request"]             # noqa: E731
    claim("stores per request", f"its stores take {_st(S1, 'store-all', 0.35):.1f}\\,ms per request", "",
          "write_contract_a6000")
    claim("equal hits at 120 GB", f"({_share(S2, 'lmcache', 'store-all', 0.35):.1f}\\% of tokens with one connector, "
          f"{_share(S2, 'offload', 'store-all', 0.35):.1f}\\% with the other)", "", "write_contract_a6000")
    _g = lambda st, c, s: 100 * (1 - _p50(st, c, "oracle", s) / _p50(st, c, "store-all", s))   # noqa: E731
    _async = max(abs(_g(S2, "offload", s)) for s in (0.35, 0.2))
    _po = _ws["pooled"]
    claim("intro: clairvoyant rule", f"a clairvoyant\nadmission rule is {-_po['oracle_vs_all/traceA600/120/lmcache@0.35']['pct']:.1f}"
          f"\\% faster through LMCache and within {abs(_po['oracle_vs_all/traceA600/120/offload@0.35']['pct']):.1f}\\% through "
          "the asynchronous connector", "", "write_contract_a6000")
    _d = lambda st, c, s: _p50(st, c, "store-all", s) - _p50(st, c, "oracle", s)          # noqa: E731
    _sav = _st(S2, "store-all", 0.35) - _st(S2, "oracle", 0.35)
    _add = _p50(S1, "lmcache", "store-all", 0.35) - _p50(S1, "lmcache", "store-none", 0.35)
    _lo, _hi = _d(S2, "lmcache", 0.35) / _sav, _add / _st(S1, "store-all", 0.35)
    _pb = _ws["per_512_token_block"]
    claim("A6000 per-block prices", f"stores\nin {_pb['cpu_store_ms']:.1f}\\,ms, loads from host memory in {_pb['cpu_load_ms']:.1f} and recomputes in "
          f"{_pb['recompute_ms']:.1f}", "", "write_contract_a6000")
    claim("store break-even", f"pays above a {100 * _pb['store_break_even_reuse']:.1f}\\% chance", "",
          "write_contract_a6000")
    _wl, _stg = _wc["workloads"], _wc["stages"]
    _rp = _ws["replicates"]
    _ag, _bg = _rp["async_oracle_gain_pct"], _rp["blocking_oracle_gain_pct"]
    _sg = lambda v: f"${v:+.1f}$".replace("$+", "$+").replace("$-", "$-")              # noqa: E731
    _rv = _rp["stage1_0.35_reversed_order"]
    assert all(x < -50 for x in _rv["lmcache_oracle_over_all_pct"]) and all(x < -30 for x in _rv["offload_oracle_over_all_pct"]), \
        "the reversed-order rerun keeps the oracle comparisons"
    _mv = (min(_rp["rerun_moves_pct"][0], _rv["moves_pct"][0]), max(_rp["rerun_moves_pct"][1], _rv["moves_pct"][1]))
    _ag = _rp["async_oracle_gain_pct"]
    assert all(abs(x) < 5 for x in _ag), "asynchronous oracle within 5% in both runs"
    assert all(abs(x) < 5 for x in _ag) and all(x > 25 for x in _bg), "the paper says the rerun kept both comparisons"
    _SG = {(r["host_gb"], r["policy"], r["speed"]): r for r in _ws["sglang_rows"]}
    _c120 = [100 * _SG[(120, q, sp)]["cached_share"] for q in ("write_through", "write_through_selective", "write_back")
             for sp in (0.35, 0.2)]
    assert max(_c120) - min(_c120) < 0.1, "the paper says all three SGLang rules cache the same share at 120 GB"
    claim("SGLang cached share", f"all three rules cache {_c120[0]:.1f}\\% of prompt tokens "
          f"({100 * _SG[(0, 'none', 0.35)]['cached_share']:.1f}\\% without the tier)", "", "write_contract_a6000")
    _reg = _ws["sglang_registered"]
    _failed = sum(not v["held"] for v in _reg.values())
    claim("SGLang registered failures", f"{['zero', 'one', 'two', 'three', 'four'][_failed]} of our "
          f"{['zero', 'one', 'two', 'three', 'four'][len(_reg)]} predictions failed", "", "write_contract_a6000")
    _wt = _ws["sglang_write_timing"]
    _k, _dr = _wt["kernel"]["selective_faster_pct"], _wt["direct"]["selective_faster_pct"]
    claim("SGLang write timing", f"by {_k[0]:.1f}, {_k[1]:.1f}\nand {_k[2]:.1f}\\% in three runs", "", "write_contract_a6000")
    _wb = _reg["S3_write_back_penalty_grows_with_load"]["ms"]
    _sgr = {(r["host_gb"], r["policy"], r["speed"]): r["p50_ms"] for r in _ws["sglang_rows"]}
    claim("SGLang write-back", f"Blocking write-back costs {_wb['0.35']:.1f}\\,ms at\n0.35$\\times$ and "
          f"{_wb['0.2']:.1f} at 0.2$\\times$ at 120\\,GB", "", "write_contract_a6000")
    assert _sgr[(40, "write_back", 0.35)] > _sgr[(0, "none", 0.35)], "the paper says write-back at 40 GB is slower than none"
    claim("SGLang write-back at 40 GB", f"({_ms(_sgr[(40, 'write_back', 0.35)])} against {_ms(_sgr[(0, 'none', 0.35)])}"
          "\\,ms)", "", "write_contract_a6000")
    claim("SGLang timing at 0.2x", f"the median by {-_reg['S2_selective_slower_by_5pct_at_120gb']['pct']['0.2']:.1f}\\% at "
          "0.2$\\times$", "", "write_contract_a6000")
    assert all(x > 0 for x in _dr), "the paper says the gap persists with direct transfers"
    _rb, _bm = _ws["robust"], _ws["b_mean_gain_over_store_removed"]
    _sm = lambda v: f"${v:.1f}$" if v < 0 else f"{v:.1f}"                              # noqa: E731
    assert all(v > 1 for v in _bm.values()), "registered (b) under the mean: gain at least the store time removed"
    assert abs(_rb["oracle_vs_all/stage2_cpu120/offload@0.35"]["mean_pct"]) < 5 and \
        _rb["oracle_vs_all/stage2_cpu120/lmcache@0.35"]["mean_pct"] < -5 and \
        _rb["oracle_vs_all/stage1_cpu40/offload@0.35"]["mean_pct"] < 0, "the comparisons keep their sign under the mean"
    _sgm = {round(_rb[f"sglang_selective_vs_write_through/{k}@0.35"]["mean_pct"], 1) for k in ("first", "r1", "r2")}
    assert len(_sgm) == 1, "the paper says the mean moved by the same amount in each SGLang run"
    claim("SGLang mean, section", f"(the mean by {-_sgm.pop():.1f}\\% in each;", "", "write_contract_a6000")
    claim("SGLang mean, intro", f"lowers mean latency by "
          f"{-_rb['sglang_selective_vs_write_through/first@0.35']['mean_pct']:.1f}\\% at the heavier load", "",
          "write_contract_a6000")

    # section 7.2 as rewritten around the pooled runs (summary.pooled, summary.cells)
    _po = _ws["pooled"]
    _C = {(c["workload"], c["host_gb"], c["connector"], c["policy"], c["speed"]): c for c in _ws["cells"]}
    _pp = lambda k: _po[k]["pct"]                                                        # noqa: E731
    claim("pooled: 120 GB oracle gains", f"the oracle lowers median TTFT by {-_pp('oracle_vs_all/traceA600/120/lmcache@0.35'):.1f}"
          f"\\% (the mean by {_mo:.1f}\\%) when the\nstore blocks and changes it by {_pp('oracle_vs_all/traceA600/120/offload@0.35'):.1f}\\% when it does not "
          f"({-_pp('oracle_vs_all/traceA600/120/lmcache@0.2'):.1f}\\% and {_pp('oracle_vs_all/traceA600/120/offload@0.2'):.1f}"
          "\\% at 0.2$\\times$, five runs per cell)", "", "write_contract_a6000")
    assert all(_po[k]["runs"] == [5, 5] for k in _po if k.startswith("oracle_vs_all/traceA600")), "five runs per cell"
    _ch = [(_C[("coder600", 120, c, p_, 0.12)]["host_hit_share"]) for c in ("lmcache", "offload") for p_ in ("store-all", "oracle")]
    _dh = 100 * (sum(_C[("coder600", 120, "offload", "oracle", 0.12)]["host_hit_share"]) / 3
                 - sum(_C[("coder600", 120, "offload", "store-all", 0.12)]["host_hit_share"]) / 3)
    assert 2.5 < _dh < 3.5, f"the paper says the oracle's host hits are three points higher on coder ({_dh:.2f})"
    claim("pooled: coder", f"by {-_pp('oracle_vs_all/coder600/120/lmcache@0.12'):.1f}\\% and "
          f"{abs(_pp('oracle_vs_all/coder600/120/offload@0.12')):.1f}\\%", "", "write_contract_a6000")
    claim("pooled: against no host tier", f"is {_pp('all_vs_no_tier/traceA600/120/lmcache@0.35'):.1f}\\% slower than no host "
          f"tier at all, through the asynchronous one\n{-_pp('all_vs_no_tier/traceA600/120/offload@0.35'):.1f}\\% faster", "",
          "write_contract_a6000")
    # in-vLLM moving vs static host tier (campaign4, notebook BR): registered P1-P3 must hold on clean blocks
    # what the campaign4 plans admit (regenerated and compared with the plans that ran by the collector)
    _cp = _wc["campaign4_plans"]
    assert _cp["host"]["40"]["static_new_admitted"] == 0, "at 40 GB the heuristic's plan holds warm-up blocks only"
    assert _cp["host"]["120"]["prior_low_count_admitted"] > 0, "the prior's 120 GB plan uses the number of arrivals"
    assert _cp["host"]["40"]["prior_low_count_admitted"] == 0
    claim("campaign4: static plan at 40 GB", f"{100 * _cp['visible_seen_once'] / _cp['visible_blocks']:.0f}\\% of them seen\nonce",
          "", "write_contract_a6000")
    assert set(_wc["harness_sha256_campaign4"]) >= {"staticstore_connector.py", "plan_static.py", "run_one.sh",
                                                    "campaigns/campaign4.sh", "campaigns/campaign4_runs.txt"}
    assert _wc["harness_sha256_before_campaign4"]["client.py"] != _wc["harness_sha256"]["client.py"]
    assert not any(r["load"]["excluded"] for r in _wc["runs"].values() if r.get("campaign") == "campaign4"), \
        "a kept campaign4 run passed the load bound: the paper says only the first attempt was discarded"
    _mv = _ws["moving_vs_static"]
    assert all(_mv["registered"].values()), _mv["registered"]
    _m40, _m120 = _mv["per_host_gb"]["40"], _mv["per_host_gb"]["120"]
    assert _m40["complete_blocks"] >= 3 and _m120["complete_blocks"] >= 3, "registered: 3 clean blocks per size"
    _w40 = _m40["within_block_pct_vs_lru"]["static"]
    _hh = _m40["mean_host_hit_share"]
    _p99 = max(abs(m["pct_vs_lru_of_mean"]["p99"]["static"]) for m in (_m40, _m120))
    claim("8.1: in-vLLM static vs recency", f"static frequency heuristic is {-_m40['pct_vs_lru']['static']:.1f}\\% faster in median "
          f"time to first token, {-max(_w40):.1f}--{-min(_w40):.1f}\\% in every block, since\nit holds "
          f"{_hh['static'] / _hh['lru']:.1f} times the host hits ({100 * _hh['static']:.1f}\\% of tokens against "
          f"{100 * _hh['lru']:.1f}\\%, as simulated before the runs); at 120\\,GB,\nwhere recency keeps nearly every reused "
          f"block, the two are within {abs(_m120['pct_vs_lru']['static']):.1f}\\%. Its p99 moves by at most {_p99:.1f}\\%. Against\n"
          f"recency, the estimated prior is {-_m40['pct_vs_lru']['prior']:.1f}\\% faster at 40\\,GB and "
          f"{_m120['pct_vs_lru']['prior']:.1f}\\% slower at 120\\,GB",
          "", "write_contract_a6000")
    claim("pooled: 40 GB store-all over none", f"adds {_pp('all_vs_none/traceA1200/40/lmcache@0.35'):.1f}\\% over storing none "
          f"when the store blocks and ${_pp('all_vs_none/traceA1200/40/offload@0.35'):.1f}$\\%", "", "write_contract_a6000")
    claim("40 GB crowding", f"through hits ({_share(S1, 'offload', 'store-all', 0.35):.1f}\\% of tokens against "
          f"{_share(S1, 'offload', 'oracle', 0.35):.1f}\\%)", "", "write_contract_a6000")
    claim("causal rule", f"lowers TTFT by {-_pp('longprompt_vs_all/traceA600/120/lmcache@0.35'):.1f}\\% on the blocking path "
          f"and raises it by {_pp('longprompt_vs_all/traceA600/120/offload@0.35'):.1f}\\% on the asynchronous one", "",
          "write_contract_a6000")
    claim("multiples under the mean", f"the blocking\nmultiples near saturation are {min(_bx['mean@0.35']):.0f} to "
          f"{max(_bx['mean@0.35']):.0f}", "", "write_contract_a6000")
    claim("slices", f"slices of Alibaba's traceA ({_wl['traceA1200']['requests']:,} and {_wl['traceA600']['requests']} "
          f"requests) and coder ({_wl['coder600']['requests']} requests)", "", "write_contract_a6000")
    assert max(c["runs"] for c in _ws["cells"]) == 5, "the paper says up to five times"
    # "held in every run": every blocking oracle run below every blocking store-all run; async within 5% of its mean
    for wl, cap, sp in (("traceA600", 120, 0.35), ("traceA600", 120, 0.2), ("coder600", 120, 0.12)):
        assert max(_C[(wl, cap, "lmcache", "oracle", sp)]["p50_ms"]) < min(_C[(wl, cap, "lmcache", "store-all", sp)]["p50_ms"])
        m = sum(_C[(wl, cap, "offload", "store-all", sp)]["p50_ms"]) / len(_C[(wl, cap, "offload", "store-all", sp)]["p50_ms"])
        assert all(abs(x / m - 1) < 0.05 for x in _C[(wl, cap, "offload", "oracle", sp)]["p50_ms"]), (wl, sp)
    _pf = _wc["sglang_profile"]["write_through"]
    assert 1.8 < _pf["overlapped_mean_ms"] / _pf["alone_mean_ms"] < 2.2, "the paper says twice as long"
    assert _pf["prefill_overlapped"] * (_pf["overlapped_mean_ms"] - _pf["alone_mean_ms"]) < 100, "a few tens of ms in all"
    claim("SGLang profile", f"({_pf['prefill_overlapped']} of {_pf['prefill_kernels']:,}".replace(",", "{,}")
          + "\nprefill kernels overlapped a copy)", "", "write_contract_a6000")

_cr = load("cori_ties.json")
if _cr:
    print("\nthe tie rule in Cori's simulator (cori_ties.json)")
    _ch, _cs = _cr["summary"]["history"], _cr["summary"]
    assert _cr["modes"][0] == "default" and len(_cr["trace_sha256"]) == 9, "nine bundled traces, the published order first"
    claim("Cori: cut inside a tie", f"inside a tie in {_ch['periods_cut_in_tie']:,}".replace(",", "{,}")
          + f" of the tuned scheduler's {_ch['periods_over_capacity']:,}".replace(",", "{,}")
          + " over-capacity periods", "", "cori_ties")
    claim("Cori: spread, best period, best runtime", f"moves a slowdown by up to {_cs['max_spread_points']:.1f} points, "
          f"moves the best period on {['zero','one','two','three','four','five','six','seven','eight','nine'][_ch['best_period_moves_traces']]} "
          f"of the nine\ntraces, and moves the best period's runtime by up to {_ch['best_runtime_change_pct']:.1f}\\%", "",
          "cori_ties")
    assert _ch["best_runtime_change_pct"] > 2 * 3, "the paper says twice the 3% of Cori's headline"
    claim("abstract: Cori", f"the tie order alone moves the best period's runtime by up to "
          f"{_ch['best_runtime_change_pct']:.1f}\\%, twice its headline margin", "", "cori_ties")

_pm = load("prefixsim_matching.json")
if _pm:
    print("\nPrefixSim matching rule (prefixsim_matching.json)")
    _PM = {(r["trace"], r["cache_blocks"], r["algo"]): r for r in _pm["rows"]}
    _cs = lambda t, s, a, first: 100 * _PM[(t, s, a)]["prefix_compute_saving_ratio" if first else "compute_saving_ratio"]
    _lead = lambda t, s, first: _cs(t, s, "random_compute", first) - _cs(t, s, "lru", first)
    K16 = 16384
    assert _lead("freeinference", K16, True) < 1, "registered: the headline survives first-miss scoring"
    claim("PrefixSim headline lead", f"RandomCompute) saves {_lead('freeinference', K16, False):.1f} points more prefill "
          "compute than LRU", "", "prefixsim_matching")
    claim("abstract: gain and loss", f"policy's {_lead('freeinference', K16, False):.1f}-point gain over LRU at the smallest cache becomes a\n"
          f"{-_lead('freeinference', K16, True):.1f}-point loss", "", "prefixsim_matching")
    claim("intro: ahead and behind", f"goes from {_lead('freeinference', K16, False):.1f} points ahead\nof LRU to "
          f"{-_lead('freeinference', K16, True):.1f} points behind", "", "prefixsim_matching")
    claim("loss on both traces", f"becomes a loss of {-_lead('freeinference', K16, True):.1f} points on\nfreeinference "
          f"and {-_lead('chutes', K16, True):.1f} on chutes", "", "prefixsim_matching")
    for label, a in (("LRU", "lru"), ("Belady (hits)", "belady"), ("RandomCompute", "random_compute"),
                     ("BeladyCompute (offline)", "belady_compute")):
        cells = []
        for t in ("freeinference", "chutes"):
            for first in (False, True):
                v = f"{_cs(t, K16, a, first):.1f}"
                cells.append(f"\\textbf{{{v}}}" if first and a in ("random_compute",) or
                             (first and a == "belady_compute" and t == "freeinference") else v)
        claim(f"matching table: {label}", f"{label} & " + " & ".join(cells) + " \\\\", "", "prefixsim_matching")
    for a in ("lru", "belady"):
        assert all(abs(_PM[k]["compute_saving_ratio"] - _PM[k]["prefix_compute_saving_ratio"]) < 1e-9
                   for k in _PM if k[2] == a), f"the paper says {a} loses nothing"
    assert _cs("freeinference", K16, "belady_compute", True) < _cs("freeinference", K16, "lru", True), \
        "the paper says the compute-aware oracle falls below LRU on freeinference"
    _H = _pm["holes"]
    assert _H["lru"]["share_requests_hit_after_hole"] == 0, "the paper says LRU's holes are all trailing"
    for a, h in _H.items():
        r = _PM[("freeinference", K16, a)]
        assert abs(h["hits_after_first_hole_share_of_blocks"] - (r["block_hit_ratio"] - r["prefix_block_hit_ratio"])) <= 1e-6, \
            f"{a}: the hole dump and the patch disagree beyond 1e-6"
    claim("holes per request", f"cuts holes\nper request from {_H['random_compute']['holes_per_request']:.1f} to "
          f"{_H['partial_node_random_compute']['holes_per_request']:.2f}, close to LRU's "
          f"{_H['lru']['holes_per_request']:.2f}", "", "prefixsim_matching")
    claim("hits behind a hole", f"({100*_H['partial_node_random_compute']['hits_after_first_hole_share_of_blocks']:.1f}\\% "
          f"of blocks are hits only behind a\nhole, against {100*_H['random_compute']['hits_after_first_hole_share_of_blocks']:.1f}\\%)",
          "", "prefixsim_matching")
    claim("difference at 256k", f"to {-_lead('freeinference', 262144, True):.1f} points at 256k blocks", "", "prefixsim_matching")
    _drop = lambda a: max(_cs(t, K16, a, False) - _cs(t, K16, a, True) for t in ("freeinference", "chutes"))
    claim("limits: ARC and S3-FIFO", f"costs ARC at most {_drop('arc'):.1f} point and S3-FIFO {_drop('s3fifo'):.1f} at the "
          "tightest cache", "", "prefixsim_matching")

# --- blocking toggled within one connector (section 6.2; notebook BW) -----------------------------------------
_bt = load("blocking_toggle_a100.json")
if _bt:
    print("\nblocking toggled within one connector (blocking_toggle_a100.json)")
    _bs = _bt["summary"]
    _br = _bs["readings"]
    _A = "blocking_toggle_a100"
    assert _br["reading"] == "isolated" and _br["validity"]["holds"] and not _bs["excluded_runs"] and not _bt["failed_runs"]
    assert len(_bt["runs"]) == 85 and {r["gpu_blocks"] for r in _bt["runs"].values()} == {4562}
    _ro, _rb, _rl = (_br["rise"][c] for c in ("offload", "offblock", "lmcache"))
    assert _ro["runs"] == _rb["runs"] == _rl["runs"] == [5, 5]
    # "within the spread of repeated runs": the stock connector's change is inside the larger of its cells' ranges
    assert abs(_ro["ms"]) < _ro["larger_range_ms"] and _rl["ms"] > _rl["larger_range_ms"]
    claim("abstract: the toggle", f"changes median time to first token by ${_ro['pct']:.1f}$\\%,\nwithin the spread of "
          f"repeated runs, through vLLM's asynchronous connector, and raises it by {_rb['pct']:.1f}\\% when the one\n"
          f"change is that the connector waits for each save; LMCache, which blocks, pays {_rl['pct']:.1f}\\%", "", _A)
    claim("intro: the toggle", f"storing every block changes median time to first token by\n${_ro['pct']:.1f}$\\% over "
          f"storing none, within the spread of repeated runs", _ro["pct"], _A)
    claim("intro: the toggle's rise", f"raises it by {_rb['pct']:.1f}\\% when that connector is changed only to wait for "
          f"each save; LMCache, which\nblocks, pays {_rl['pct']:.1f}\\% there", "", _A)
    _v = _br["validity"]
    assert _v["min_waits"] > 0 and all(r["blocking"]["waits"] == 0 for r in _bt["runs"].values()
                                       if r["connector"] == "offblock" and r["policy"] == "store-none")
    claim("toggle: validity", f"({_v['offblock_none_ms']['mean_p50_ms']:.1f}\nagainst "
          f"{_v['offload_none_ms']['mean_p50_ms']:.1f}\\,ms, inside both cells' spreads) and never waits", "", _A)
    assert _v["gap_ms"] <= min(_v["offblock_none_ms"]["range_ms"], _v["offload_none_ms"]["range_ms"])
    claim("toggle: rises", f"{_rb['pct']:.1f}\\% ({_rb['ms']:.1f}\\,ms; the larger spread over runs is "
          f"{_rb['larger_range_ms']:.1f}), LMCache's by {_rl['pct']:.1f}\\% and the original's by ${_ro['pct']:.1f}$\\%", "", _A)
    _d, _pm = _br["dose_ms_per_request"], _br["rise_per_ms_of_dose"]
    claim("toggle: dose", f"Its saves take {_d['offblock']:.1f}\\,ms per request and LMCache's stores {_d['lmcache']:.1f}, "
          f"so a millisecond stored\ncosts the median request {_pm['offblock']:.1f} and {_pm['lmcache']:.1f}\\,ms", "", _A)
    assert _bt["calibration"]["k"] == 1.3 and _bt["stack"]["num_gpu_blocks_override"] == 4562
    claim("toggle: mapping", "4{,}562 blocks and every rate multiplied by 1.3", "", _A)
    _bc = {(c["a6000_rate"], c["connector"], c["policy"]): c for c in _bs["cells"]}
    _dose = lambda r, c: sum(_bc[(r, c, "store-all")]["store_ms_per_request"]) / _bc[(r, c, "store-all")]["runs"]  # noqa: E731
    _sw = {x["a6000_rate"]: x for x in _bs["sweep"]}
    assert sorted(_sw) == [0.1, 0.15, 0.2, 0.275, 0.35, 0.425]
    assert {c["runs"] for c in _bs["cells"]} == {2, 3, 5}
    _per = lambda r: (_sw[r]["lmcache"]["ms"] / _dose(r, "lmcache"),                    # noqa: E731
                      _sw[r]["offblock_vs_offload_none"]["ms"] / _dose(r, "offblock"))
    _lo = [v for r in (0.1, 0.15, 0.2) for v in _per(r)]
    claim("toggle: sweep", f"that cost is {min(_lo):.1f}--{max(_lo):.1f}\\,ms up to 0.2$\\times$, where an\nadditive price "
          f"is about right, {min(_per(0.275)):.1f}--{max(_per(0.275)):.1f} at 0.275$\\times$ and "
          f"{min(_per(0.425)):.0f}--{max(_per(0.425)):.0f} at 0.425$\\times$", "", _A)
    assert 8 < min(_per(0.425)) / max(_per(0.35)) and max(_per(0.425)) / min(_per(0.35)) < 12, "the paper says tenfold"
    _be = [r["errors"] for r in _bt["runs"].values() if r["errors"]]
    assert max(_be) <= 2
    claim("toggle: lost requests", f"{len(_be)} of those {len(_bt['runs'])} runs lost one or two requests", "", _A)
    claim("toggle: both hosts", f"{_rl['pct']:.1f}\\% here and {_upp:.1f}\\% on the A6000 need not agree", "", _A)

# --- an independent implementation of the reaction policies (section 5.9; notebook BL) --------------
_bf = load("baseline_fairness.json")
if _bf:
    print("\nseeds and baseline fairness (baseline_fairness.json)")
    _bs = _bf["summary"]
    _rr = load("reactive_real_full_lrb.json")
    for r in _bf["rows"]:                                   # seed 0 is the table's run (4-decimal rounding)
        t0 = next(x for x in _rr["traces"][r["trace"]]["rows"] if abs(x["cache_frac"] - r["cache_frac"]) < 1e-9)
        for a in ("lecar", "cacheus"):
            assert abs(100 * t0[f"{a}_over_belady"] - r["seeds"][a]["seed0"]) < 0.006, (r["trace"], a)
    claim("adaptive seeds", f"over ten seeds they move by at most {_bs['max_seed_spread_pts']:.1f} points, and no seed\nlifts "
          f"an adaptive design more than {_bs['max_lead_perfect']:.1f} points above the best pure rule", "", "baseline_fairness")
    _sk = [-r["sketch_minus_exact"] for r in _bf["rows"]]
    assert min(_sk) > 0, "the paper says the exact counts favour W-TinyLFU at every operating point"
    claim("W-TinyLFU sketch", f"which scores {min(_sk):.1f} to {max(_sk):.1f} points\nhigher than a 4-bit Count-Min sketch",
          "", "baseline_fairness")
    assert not any(_bf["registered"].values()), "8.2 says both registered predictions failed"
    claim("8.2: failed registrations", f"reaches {_bs['max_lead_ghost1']:.1f} points (we predicted at most 5),\nand the sketch "
          f"moves W-TinyLFU by up to {_bs['max_abs_sketch_change']:.1f} (at most 2)", "", "baseline_fairness")
    _BF = {(r["trace"], r["cache_frac"]): r for r in _bf["rows"]}
    _g = lambda k: [_BF[(t, 0.02)]["lfu_ghost"][k] for t in ("conversation", "toolagent")]   # noqa: E731
    _pf = [_BF[(t, 0.02)]["lfu_perfect"] for t in ("conversation", "toolagent")]
    claim("ghost LFU", f"from {_g('0')[0]:.1f}\\% and {_g('0')[1]:.1f}\\% of Belady to {_g('1')[0]:.1f}\\% and "
          f"{_g('1')[1]:.1f}\\%, and\nfour caches' worth to {_g('4')[0]:.1f}\\% and {_g('4')[1]:.1f}\\%, against "
          f"{_pf[0]:.1f}\\% and {_pf[1]:.1f}\\% with every count kept", "", "baseline_fairness")

_pq, _rq, _mq = load("prefixsim_mooncake.json"), load("reactive_real_full_lrb.json"), load("modern_baselines.json")
if _pq and _rq and _mq:
    print("\nlibCacheSim on our traces (prefixsim_mooncake.json)")
    _LQ = {(r["trace"], r["cache_frac"], r["algo"]): r for r in _pq["rows"]}
    _theirs = lambda t, f, a, first=False: 100 * _LQ[(t, f, a)]["prefix_block_hit_ratio" if first else "block_hit_ratio"] / \
        _LQ[(t, f, "belady")]["block_hit_ratio"]
    _ours = {}
    for t in ("conversation", "toolagent"):
        for r, m in zip(_rq["traces"][t]["rows"], _mq["traces"][t]["rows"]):
            f, b = r["cache_frac"], r["belady"]
            _ours[t, f] = {"lru": r["lru"] / b, "lfu": r["h2o"] / b, "fill": r["static"] / b, "arc": r["arc"] / b,
                           "lecar": r["lecar"] / b, "cacheus": r["cacheus"] / b, "s3fifo": m["s3fifo_over_belady"],
                           "sieve": m["sieve_over_belady"], "wtinylfu": m["wtinylfu_over_belady"]}
    _FR = sorted({k[1] for k in _ours})
    _diff = lambda a: [100 * _ours[k][a] - _theirs(k[0], k[1], a) for k in _ours]
    claim("lru/arc/sieve agree", f"Its LRU, ARC and SIEVE agree with ours\nwithin {max(abs(x) for a in ('lru', 'arc', 'sieve') for x in _diff(a)):.1f} "
          f"points of Belady and its CACHEUS within {max(abs(x) for x in _diff('cacheus')):.1f}", "", "prefixsim_mooncake")
    claim("lfu lower", f"it scores up to {max(_diff('lfu')):.1f} points lower; LeCaR and W-TinyLFU, which use\nfrequency, "
          f"score up to {max(_diff('lecar')):.1f} and {max(_diff('wtinylfu')):.1f} lower, and its S3-FIFO "
          f"{max(_diff('s3fifo')):.1f} lower at the largest tier", "", "prefixsim_mooncake")
    assert max(_ours, key=lambda k: 100 * _ours[k]["s3fifo"] - _theirs(k[0], k[1], "s3fifo"))[1] == max(_FR)
    _plain = lambda t, f: max(_theirs(t, f, "lru"), _theirs(t, f, "lfu"))
    _adapt = lambda t, f: max(_theirs(t, f, a) for a in ("arc", "lecar", "cacheus"))
    f0 = min(_FR)
    claim("in-cache best plain at 2%", f"falls to {_plain('conversation', f0):.1f}\\% and {_plain('toolagent', f0):.1f}\\% of "
          "Belady", "", "prefixsim_mooncake")
    _g0 = max(_adapt(t, f0) - _plain(t, f0) for t in ("conversation", "toolagent"))
    claim("adaptive gain at 2%", f"up to {_g0:.1f} points, and S3-FIFO beats it on both traces", "", "prefixsim_mooncake")
    assert all(_theirs(t, f0, "s3fifo") > _plain(t, f0) for t in ("conversation", "toolagent"))
    claim("intro: at the tightest tier", f"({_g0:.1f} at the tightest tier when it does not)", "", "prefixsim_mooncake")
    _up = [f for f in _FR if f > f0]
    claim("agree from 5%", f"the\nadaptive gain staying within {max(_adapt(t, f) - _plain(t, f) for t in ('conversation', 'toolagent') for f in _up):.1f} "
          "points", "", "prefixsim_mooncake")
    assert all(_theirs(t, f, a) <= _plain(t, f) for t in ("conversation", "toolagent") for f in _up
               for a in ("s3fifo", "sieve", "wtinylfu")), "the paper says no one-hit-wonder design beats it from 5% up"
    _fm = lambda a: max(_theirs(t, f, a) - _theirs(t, f, a, True) for t in ("conversation", "toolagent") for f in _FR)
    claim("first-miss on our traces", f"moves libCacheSim's ARC, LeCaR, S3-FIFO and SIEVE by at most "
          f"{max(_fm(a) for a in ('arc', 'lecar', 's3fifo', 'sieve')):.1f}\npoints on these traces, CACHEUS by {_fm('cacheus'):.1f} "
          f"and W-TinyLFU by {_fm('wtinylfu'):.1f}", "", "prefixsim_mooncake")

# --- capacity ladder, causal magnitude scale (section 5.3, audit H2) ---------------------------
def _sg(v):
    return "0.0" if round(v, 1) == 0 else f"{v:+.1f}"


d = load("capacity_ladder_fixed.json")
if d:
    print("\ncapacity ladder, causal scale (experiments/capacity_ladder_fixed.json)")
    by = {(r["eval"], r["rung"]): r for r in d["results"]}
    # The paper now claims monotone conversion on BOTH traces, rungs ordered by AUC.
    for tr in ("conversation", "toolagent"):
        rungs = sorted(("count", "linear", "gbdt", "mlp"), key=lambda r: by[(tr, r)]["auc_cross_trace"])
        vals = [by[(tr, r)]["captured_of_attainable_pct"] for r in rungs]
        assert vals == sorted(vals), f"{tr}: ladder not monotone in AUC ({list(zip(rungs, vals))})"
    best = max(by[(tr, r)]["captured_pct"] for tr in ("conversation", "toolagent")
               for r in ("linear", "gbdt", "mlp"))
    assert best < by[("conversation", "ceiling")]["captured_pct"], "a split-time model passed its own ceiling"

# --- belief magnitude control, causal scale (section 5.3) -----------------------------------
d = load("belief_controls.json")
if d:
    print("\nbelief controls (experiments/belief_controls.json)")
    s2 = d["summary"]

# --- staleness guard ---------------------------------------------------------------
# An artifact older than the code that produces it is not evidence about the current code.
# This is not hypothetical: three artifacts the paper cited were generated before a
# tie-break fix landed in two of the DENOMINATOR routines, and regenerating them moved the
# headline table by up to 39 points. Nothing caught it, because every check compared
# artifacts to the paper and none compared artifacts to their own dependencies.
SRC = ROOT / "src" / "stoa"
from artifact_deps import DEPENDS_ON, PRODUCERS, READERS  # noqa: E402  (shared with record_provenance.py)
# mtime alone gave a false positive during pass 7's mutation testing: restoring a file from
# backup moves the timestamp without changing a byte. The manifest records what each artifact
# was actually generated from, so a moved timestamp with a matching digest is silent and a
# differing digest is reported with both digests named.
_PROV = EXP / ".provenance.json"
_manifest = json.loads(_PROV.read_text()) if _PROV.exists() else None
# The guards that consume DEPENDS_ON run in the final block, after every load(). From here
# they could not see artifacts loaded further down, and one escaped that way: the §AA defect,
# reintroduced by later insertions above them. See §AO.

# The released prose -- README.md, paper/README.md, REPRODUCIBILITY.md -- restates the paper's
# headline numbers, and nothing checked it. Twice now a correction landed in the .tex and not in
# the markdown, most recently leaving the repository's front page advertising the two numbers a
# re-verification pass had just falsified. These are the quantities a reader meets first.
# §5.2's table: the paper's headline, and for twelve passes backed by nothing. Every row is
# now derived from one artifact computed in one frame. See §AN for what the old numbers were
# and why they could not all be right at once.
# Trace sizes and the length dependence of headroom, from headroom_by_length.json -- which has a
# producer. Its predecessor (mooncake_length_sweep.json) had none, carried no headroom column at
# all, and the paper's "87%" / "81.0% to 87.2%" predated the §W fix while §5.8 said 80% (§AO).
d = load("headroom_by_length.json")
if d:
    print("\nheadroom by length (experiments/headroom_by_length.json)")
    rows = {(r["trace"], r["requests"]): r for r in d["rows"]}
    full = {r["trace"]: r for r in d["rows"] if r["full_trace"]}

    def _tex(n: int) -> str:
        return f"{n:,}".replace(",", "{,}")

    claim("requests per trace, conversation then toolagent",
          f"conversation, {_tex(full['conversation']['requests'])} requests; "
          f"toolagent, {_tex(full['toolagent']['requests'])}",
          f"{full['conversation']['requests']} / {full['toolagent']['requests']}", "full_trace rows")
    _h = round((full["conversation"]["headroom_pct"] + full["toolagent"]["headroom_pct"]) / 2)
    assert _h == 93, "the limits section rounds the two-trace headroom to the 93.5/91.8 pair quoted in section 4"

PROSE_FILES = ("README.md", "paper/README.md", "REPRODUCIBILITY.md")
_elh = load("evidence_ladder.json")
if _elh:
    _r5 = {r["trace"]: r for r in _elh["rows"] if r["split"] == 0.5 and r["actions"] == "tier"}
    HEADLINE = {f"dead visible share, {t}": f"{_r5[t]['dead_visible_pct']:.1f}%" for t in ("conversation", "toolagent")}
    HEADLINE.update({f"reference, dead blocks last, {t}": f"{_r5[t]['captured_pct']['visible-dead-last']:.1f}%"
                     for t in ("conversation", "toolagent")})
    failures += verify.prose_drift(PROSE_FILES, HEADLINE, ROOT, trigger="dead")

# The lab notebook legitimately records superseded measurements -- rewriting them would destroy
# the record. But an unmarked one reads as current: §V.2 stated "shuffling the arrival order
# costs 1.8 / 3.0 points, so FCFS ordering contributes little" long after §AC measured 14.1 and
# falsified it. History is fine; unlabelled history is not.
SUPERSEDED_VALUES = {
    "90.4%": "reachable share, conversation (now 83.5%)",
    "52.8%": "reachable share, toolagent (now 19.0%)",
    "89.5%": "FCFS of attainable, toolagent (now 50.2%)",
    "93.2%": "FCFS of attainable, conversation (now 87.4%)",
    "-825.7%": "ladder constant, toolagent (now -60.6%)",
    "\u2212825.7%": "ladder constant, toolagent (now -60.6%)",
}
# "paper carried | regenerated" is an explicit before/after column header -- the value is
# labelled superseded, just in different words. Accepting it is not a weakening.
# The 68 checks above are PRESENCE tests: they ask whether the correct value appears in the
# paper. They do not ask whether a superseded one also appears. With 90% and 53% injected into
# the abstract -- the two values §AC falsified -- all 68 passed, because the correct values were
# still there in §5. A retracted number can therefore sit in the abstract indefinitely.
# The paper does cite superseded figures legitimately, but only in the paragraph that retracts
# them, so the marker scope is the paragraph rather than the section.
SUPERSEDED_IN_PAPER = {
    "90.4": "reachable share, conversation (now 83.5)",
    "52.8": "reachable share, toolagent (now 19.0)",
    "89.5": "FCFS of attainable, toolagent (now 50.2)",
    "93.2": "FCFS of attainable, conversation (now 87.4)",
    "-154.6": "ladder constant, conversation (now -46.1)",
    "-825.7": "ladder constant, toolagent (now -60.6)",
    "64--88": "calibration headroom (now 60--83)",
    "67--90": "calibration headroom under 256-token blocks (now 60--83, §AO)",
    "19 points": "LRB band width (2.1 between repairs, 17 to the reimplementation)",
    # Non-bold, so the emphasis guard could not see them; they survived the §AN correction.
    "share from 3\\%": "split-instant reachable share (now 5.3%)",
    "and 2\\% to": "split-instant reachable share, toolagent (now 4.1%)",
    "87.2\\%": "headroom at full length (now 79.8-79.9%)",
    "The 97\\%": "the unreachable share (now ~95%, section 5.2)",
    # Retracted CLAIMS, not numbers (audit H6). The conclusion and the related-work section both
    # restated the decoupling result as "the contribution" for months: no number, so no number
    # check could see them. A retracted claim may appear only inside a paragraph retracting it.
    "decoupling": "the retracted decoupling result (section T)",
    "neither yes nor no": "the retracted decoupling framing",
    "ranking quality improves substantially while": "the retracted decoupling claim",
    "an oracle's ordering would recover": "contradicts section 5.2: most of the gap is unreachable",
    "ranking does not convert": "the retracted decoupling claim",
    # The leaky arrival design's readings (audit H2, notebook section AP).
    "50.2": "FCFS of attainable, toolagent, from the leaky arrival design",
    "19.0\\%": "reachable share at arrival, toolagent, from the leaky arrival design",
    "worth 14 points": "arrival order's value, from the leaky arrival design",
    "timing multiplier": "arrival ceiling / split ceiling, from the leaky arrival design",
    "of what is reachable": "FCFS against a mixed-scale ceiling that is not an upper bound",
    # The unfair order comparison (notebook AQ) and residue found on the 2026-10-19 pass.
    "2--26": "FCFS lead over the ranker, a magnitude difference read as order",
    "10--27": "FCFS lead over a shuffled order, a magnitude difference read as order",
    "81--94": "agentic headroom from nested-prefix samples",
    "0.88--0.95": "kvct LRU/Belady from a superseded artifact",
    "deciding well": "order barely matters; the withdrawn FCFS reading",
    "eleventh entry": "a catalogue entry that no longer exists",
    # Values from billing creations as reads (notebook AS).
    "94.7": "unreachable share with creations billed (now 84.4)",
    "95.9": "unreachable share with creations billed (now 87.6)",
    "18--39": "tie shift under the creation-billing defect (now 14--29)",
    "at least three times": "a claim the corrected bill falsifies",
    "within 2.1 points of each other": "order spread under the creation-billing defect (now 5.3)",
    # The split-time ceiling was a tie rule (notebook AZ): its headline and every ratio against it.
    "2.3--4.9": "estimated prior / split-time ceiling, against a tie-rule reference (section AZ)",
    "84.4\\% and 87.6\\%": "the 'unreachable share', a tie rule (section AZ)",
    "out of a split-time policy's reach": "the retracted section V-B headline (section AZ)",
}
for _tex in PAPER_SOURCES:
    failures += verify.unmarked_superseded(
        _tex.read_text(), SUPERSEDED_IN_PAPER,
        label=str(_tex.relative_to(ROOT)), markers=verify.PAPER_MARKERS, scope="paragraph")

# A dangling path carries no wrong number, so every earlier stale-prose sweep missed it.
# Makefile included: it is now the committee's entry point, so a target naming a deleted
# script is the same defect as a claim table row pointing at a moved artifact (§AK).
for _doc in ("REPRODUCIBILITY.md", "README.md", "paper/README.md", "data/README.md",
             "Makefile"):
    _p = ROOT / _doc
    if _p.exists():
        _t = _p.read_text()
        failures += verify.dangling_paths(_t, ROOT, _doc)
        failures += verify.broken_entry_points(_t, _doc)

# Stated test counts (audit M1): the README said 173, REPRODUCIBILITY 163 and the Makefile 231 while
# the suite held 261. A count is a claim like any other; collect the suite and compare.
import re as _re
import subprocess as _sp

_col = _sp.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
               capture_output=True, text=True)
_m = _re.search(r"(\d+) tests? collected", _col.stdout)
if _m:
    _n = int(_m.group(1))
    _pat = _re.compile(r"(?:# |\| |all \*\*|— |min   )(\d+)\*{0,2} tests\b")
    for _doc in ("README.md", "REPRODUCIBILITY.md", "Makefile", "paper/README.md"):
        _p = ROOT / _doc
        if not _p.exists():
            continue
        for _hit in _pat.finditer(_p.read_text()):
            if int(_hit.group(1)) != _n:
                failures.append(f"{_doc} says {_hit.group(1)} tests; the suite collects {_n}.")
else:
    failures.append("could not collect the test suite to check stated test counts")

NOTEBOOK = ROOT / "docs" / "claims_dependency.md"
if NOTEBOOK.exists():
    failures += verify.unmarked_superseded(
        NOTEBOOK.read_text(), SUPERSEDED_VALUES, label="docs/claims_dependency.md")

# Figures are artifacts too, one level down: make_figures.py reads experiments/*.json and
# writes paper/figs/*.pdf. The paper embeds the PDF, not the JSON, so a figure older than the
# data it plots ships a picture of a number the text no longer makes -- and nothing said so.
# The build that caught this had figures fifteen days older than the artifacts they drew from.
# Only what the paper embeds. Five rules lived here for two passes; four aimed at figures no
# `.tex` file includes, so the guard read as covering the artifact -> figure edge while
# covering one fifth of it. `make_figures.py` still produces the others for a longer version;
# they are regenerable and unguarded, which is the honest description of an unused plot.
FIG_SOURCES = {
    "fig_contract.pdf": ("write_contract_a6000.json",),
    "fig_conventions.pdf": (),
    "fig_ties.pdf": ("ties_by_capacity.json",),
    "fig_price.pdf": ("migration_ledger.json", "measured_migration.json"),
}
FIGS = ROOT / "paper" / "figs"
failures += verify.stale_figures(FIG_SOURCES, FIGS, EXP)
# A freshness rule can only protect what it is told about, and for two passes the list did
# not match what the paper embeds. `fig_architecture` (a schematic, no longer embedded since §IV was
# compressed) stays declared data-free, because an exemption on the record is not an omission.
failures += verify.figure_coverage_gaps(
    PAPER_SOURCES,
    FIG_SOURCES, data_free=("fig_architecture.pdf", "fig_conventions.pdf"))

# The last edge of the chain: a correction in the .tex is not a correction until the PDF is
# rebuilt, and the PDF is what a reviewer reads.
_paper = ROOT / "paper"
# The constrained quantity is the BODY's page count, not the file's. Measuring the file
# agreed with the truth only while the references happened to fit on the body's last page.
# The one requirement the CfP says can cost the paper, and the one no guard had ever looked
# at: `ANONYMIZED` sat in main.tex through eleven passes. Network check is opt-in
# (STOA_CHECK_URL=1) so an offline run cannot silently report it as passing.
failures += verify.availability_url_problems(
    _paper / "main.tex", check_network=os.environ.get("STOA_CHECK_URL") == "1")
# PVLDB Vol. 20: "All content, including any appendices and acknowledgements but excluding the
# references, must fit on the given number of pages" (12 for EA&B). Unlike ICDE, the
# acknowledgement counts, so the body ends only at the references.
failures += verify.page_limit_violation(_paper / "main.pdf", limit=12,
                                        end_headings=("REFERENCES",))
failures += verify.bibtex_problems(_paper / "main.blg")
failures += verify.author_block_problems(_paper / "main.tex")
failures += verify.leaked_annotations(_paper / "main.pdf")
failures += verify.type3_fonts(_paper / "main.pdf")
_cited = set()
for _t in PAPER_SOURCES:
    for _m in re.findall(r"\\cite[a-z]*\{([^}]*)\}", _t.read_text()):
        _cited |= {k.strip() for k in _m.split(",")}
failures += verify.citation_hygiene((ROOT / "docs" / "references.bib").read_text(), _cited)
PDF_SOURCES = [*PAPER_SOURCES,
               *[FIGS / f for f in FIG_SOURCES], ROOT / "docs" / "references.bib",
               # the vendored PVLDB template: a template update changes the PDF too
               *(_paper / f for f in ("acmart.cls", "pvldb.sty", "ACM-Reference-Format.bst"))]
_pdf_manifest = _paper / ".build_manifest.json"
failures += verify.stale_paper_pdf(
    _paper / "main.pdf", PDF_SOURCES,
    json.loads(_pdf_manifest.read_text()) if _pdf_manifest.exists() else None)

# Which emphasised numbers is nothing watching? MIN_CHECKS below guarantees the checker does a
# certain AMOUNT of work; this guarantees it works on the right things. Twelve passes guarded
# numbers that were in artifacts and never asked the reverse question -- which is how the
# paper's headline 97% sat unbacked in §5.2.
failures += verify.unbacked_emphasised_numbers(
    PAPER_SOURCES,
    " ".join(_ASSERTED),
    allow=(
        # Definitional, not measured: these come from the formulation or the venue, not a run.
        "12 pages", "50", "fifty",
    ))

# --- artifact guards, LAST so every load() above is visible to them -------------------
# Artifacts this paper does not cite are not held to freshness here: their staleness cannot
# affect a number the paper states. They are named, not silently dropped.
_IN_PAPER = {k: v for k, v in DEPENDS_ON.items() if k not in NOT_IN_THIS_PAPER}
print(f"\n[skip] freshness of {sorted(set(DEPENDS_ON) - set(_IN_PAPER))}: not cited by this paper")
failures += verify.undeclared_artifacts(_LOADED, DEPENDS_ON, EXP)
failures += verify.stale_artifacts(_IN_PAPER, EXP, SRC, manifest=_manifest, scripts=ROOT / "scripts")
failures += verify.producer_problems(_IN_PAPER, ROOT / "scripts", SRC, readers=READERS, producers=PRODUCERS)

# --- coverage guards, LAST so `checked` is final -----------------------------------
# Sitting mid-file, this counted only the checks declared above it and passed while
# a third of the paper went unchecked.
# Every artifact the paper cites, and only those. `capacity_ladder.json` (superseded) and
# `split_sensitivity.json` (not cited) used to be here, so a reproducer was told they were required.
REQUIRED = ("reactive_real_full_lrb.json", "headroom_by_length.json", "lrb_retraction.json",
            "lrb_sweep.json", "calibration_sensitivity.json", "sampling_study.json",
            "arrival_admission.json", "belief_controls.json", "capacity_ladder_fixed.json",
            "source_stats.json", "reactive_kvct_sweep.json", "tier_only.json",
            "hazard_prior.json", "hazard_prior_tier.json", "hazard_prior_rescaled.json",
            "hazard_prior_tier_rescaled.json", "online_admission.json", "bailian_hazard_birthx.json",
            "reactive_cost.json", "measured_migration.json", "migration_ledger.json",
            "evidence_ladder.json", "reuse_split.json", "ceiling_ties.json", "modern_baselines.json", "baseline_fairness.json",
            "evidence_ladder_bailian.json", "prefix_validity.json", "serving_tiers_a100.json",
            "measured_table.json", "irm_departure.json", "irm_departure_bailian.json", "eval_window.json",
            "age_rules.json", "age_rules_bailian.json", "ski_rental.json", "reservation.json",
            "session_age.json", "ties_by_capacity.json", "physical_ledger.json", "lrb_seeds.json",
            "prefixsim_matching.json", "prefixsim_mooncake.json", "write_contract_a6000.json",
            "cori_ties.json")
missing = [n for n in REQUIRED if not (EXP / n).exists()]
if missing:
    failures.append("artifacts absent, so their claims went unchecked: " + ", ".join(missing))
MIN_CHECKS = 60
if checked < MIN_CHECKS:
    failures.append(f"only {checked} claims checked; expected at least {MIN_CHECKS}. "
                    "A pass with too few checks means artifacts are missing, not that the "
                    "paper is correct. Raise this floor whenever you add claims, and lower "
                    "it only when you delete them deliberately.")

# "located" was wrong: this is checks PASSED, not claims found. The earlier wording let a
# run with three failures read as a coverage shortfall, which is a different and milder thing.
print(f"\n{checked - len(failures)}/{checked} checks passed "
      f"({len(failures)} failing).")
if failures:
    print("\nFAILED:")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("All checked numbers appear verbatim in paper/*.tex.")
