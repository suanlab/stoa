#!/usr/bin/env python3
"""Seeds and baseline fairness for the reaction comparison (notebook BS, simulated-panel item 9).

Three questions about Table `tab:adaptive` (run_reactive_real.py, seed 0, one LFU):

  seeds     LeCaR and CACHEUS draw their victim expert at random. Rerun both with seeds 0-9 at the same
            eight operating points and report min, mean and max over Belady. The table's seed-0 value
            must lie in the band (asserted).
  lfu       The "best pure" rule includes an LFU that keeps every block's count forever (perfect LFU),
            which no bounded cache can afford, and which makes the comparison conservative for the
            adaptive designs. Replace it by an LFU that keeps counts only for resident blocks plus a
            ghost list of the g*C most recently evicted ones (g = 0, 1, 4), and recompute the best pure
            rule. Registered before the run: the best adaptive design's lead over the best pure rule
            stays at or below 5 points at every operating point with perfect LFU replaced by g = 1.
  sketch    W-TinyLFU as reimplemented (stoa.modern) keeps exact, periodically halved counts. Rerun it
            with a Count-Min sketch as in the paper: 4 rows, width the next power of two >= C, 4-bit
            saturating counters, every counter halved each 10*C accesses (the same reset period as the
            exact version), no doorkeeper. Registered: the sketch changes W-TinyLFU's share of Belady
            by at most 2 points at every operating point.

Same traces, tier sizes and hit-rate definition as run_reactive_real.py.
Usage: python3 scripts/run_baseline_fairness.py   ->  experiments/baseline_fairness.json
"""
from __future__ import annotations

import hashlib
import heapq
import json
import statistics
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stoa.eval.online import simulate_arc, simulate_fast  # noqa: E402
from stoa.experts import simulate_cacheus, simulate_lecar  # noqa: E402
from stoa.modern import simulate_wtinylfu  # noqa: E402
from stoa.mooncake import load_mooncake  # noqa: E402

TRACES = {"conversation": "data/mooncake_conversation_trace.jsonl",
          "toolagent": "data/mooncake_toolagent_trace.jsonl"}
FRACS = (0.02, 0.05, 0.10, 0.20)
SEEDS = range(10)
GHOSTS = (0, 1, 4)


def lfu_bounded(wl, slots: int, ghost_mult: int) -> float:
    """LFU (LRU among equal counts) that remembers counts for resident blocks and the ghost_mult*slots most
    recently evicted ones; a block outside both restarts at one. Returns the hit rate."""
    cap, gcap = max(1, slots), ghost_mult * max(1, slots)
    cnt: dict[str, int] = {}
    last: dict[str, int] = {}
    cache: set[str] = set()
    ghost: OrderedDict[str, int] = OrderedDict()
    heap: list[tuple] = []
    hits = 0
    for t, (_s, x) in enumerate(wl.accesses):
        if x in cache:
            hits += 1
            cnt[x] += 1
        else:
            if len(cache) >= cap:
                while True:
                    c, lu, v = heapq.heappop(heap)
                    if v in cache and cnt[v] == c and last[v] == lu:
                        break
                cache.discard(v)
                if gcap:
                    ghost[v] = cnt[v]
                    if len(ghost) > gcap:
                        ghost.popitem(last=False)
                del cnt[v]
            cnt[x] = ghost.pop(x, 0) + 1
            cache.add(x)
        last[x] = t
        heapq.heappush(heap, (cnt[x], t, x))
    return hits / len(wl.accesses)


def wtinylfu_sketch(wl, cache_slots: int, window_frac: float = 0.01, protected_frac: float = 0.8,
                    sample_mult: int = 10) -> float:
    """stoa.modern.simulate_wtinylfu with its exact counts replaced by a 4-bit Count-Min sketch."""
    c = max(2, cache_slots)
    w_cap = max(1, int(round(window_frac * c)))
    main_cap = c - w_cap
    p_cap = max(1, int(protected_frac * main_cap))
    width = 1 << (c - 1).bit_length()
    rows = [[0] * width for _ in range(4)]
    idx: dict[str, tuple[int, ...]] = {}

    def cells(x):
        h = idx.get(x)
        if h is None:
            d = hashlib.blake2b(x.encode(), digest_size=16).digest()
            h = idx[x] = tuple(int.from_bytes(d[4 * i:4 * i + 4], "little") % width for i in range(4))
        return h

    def est(x):
        return min(rows[i][j] for i, j in enumerate(cells(x)))

    window: OrderedDict[str, None] = OrderedDict()
    prob: OrderedDict[str, None] = OrderedDict()
    prot: OrderedDict[str, None] = OrderedDict()
    sample, seen, hits = sample_mult * c, 0, 0

    for _s, x in wl.accesses:
        for i, j in enumerate(cells(x)):
            if rows[i][j] < 15:
                rows[i][j] += 1
        seen += 1
        if seen >= sample:
            for r in rows:
                for j in range(width):
                    r[j] >>= 1
            seen = 0
        if x in window:
            hits += 1
            window.move_to_end(x)
            continue
        if x in prot:
            hits += 1
            prot.move_to_end(x)
            continue
        if x in prob:
            hits += 1
            del prob[x]
            prot[x] = None
            if len(prot) > p_cap:
                d, _ = prot.popitem(last=False)
                prob[d] = None
            continue
        window[x] = None
        if len(window) > w_cap:
            cand, _ = window.popitem(last=False)
            if len(prob) + len(prot) < main_cap:
                prob[cand] = None
            else:
                victim = next(iter(prob)) if prob else next(iter(prot))
                if est(cand) > est(victim):
                    (prob if victim in prob else prot).pop(victim)
                    prob[cand] = None
    return hits / len(wl.accesses)


def pct(x: float) -> float:
    return round(100 * x, 2)


def main() -> int:
    rows = []
    for name, path in TRACES.items():
        wl = load_mooncake(str(ROOT / path))
        for frac in FRACS:
            s = max(1, int(frac * len(wl.items)))
            b = simulate_fast(wl, "belady", s).hit_rate
            lru, lfu, static = (simulate_fast(wl, p, s).hit_rate for p in ("lru", "h2o", "static"))
            seeds = {a: [f(wl, s, seed=k).hit_rate / b for k in SEEDS]
                     for a, f in (("lecar", simulate_lecar), ("cacheus", simulate_cacheus))}
            lfu_g = {g: lfu_bounded(wl, s, g) / b for g in GHOSTS}
            wt_exact = simulate_wtinylfu(wl, s).hit_rate / b
            wt_sketch = wtinylfu_sketch(wl, s) / b
            arc = simulate_arc(wl, s).hit_rate / b
            pure_perfect = max(lru, lfu, static) / b
            pure_g1 = max(lru / b, lfu_g[1], static / b)
            best_adapt = max(arc, *(max(v) for v in seeds.values()))
            row = {"trace": name, "cache_frac": frac, "slots": s, "belady_hit_rate": round(b, 6),
                   "seeds": {a: {"seed0": pct(v[0]), "min": pct(min(v)), "mean": pct(statistics.mean(v)),
                                 "max": pct(max(v))} for a, v in seeds.items()},
                   "lfu_perfect": pct(lfu / b), "lfu_ghost": {str(g): pct(v) for g, v in lfu_g.items()},
                   "best_pure_perfect_lfu": pct(pure_perfect), "best_pure_ghost1_lfu": pct(pure_g1),
                   "arc": pct(arc), "best_adaptive_any_seed": pct(best_adapt),
                   "lead_over_pure_perfect": round(100 * (best_adapt - pure_perfect), 2),
                   "lead_over_pure_ghost1": round(100 * (best_adapt - pure_g1), 2),
                   "wtinylfu_exact": pct(wt_exact), "wtinylfu_sketch": pct(wt_sketch),
                   "sketch_minus_exact": round(100 * (wt_sketch - wt_exact), 2)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    reg = {"lead_over_pure_ghost1_le_5": all(r["lead_over_pure_ghost1"] <= 5 for r in rows),
           "sketch_within_2": all(abs(r["sketch_minus_exact"]) <= 2 for r in rows)}
    seed0 = json.loads((ROOT / "experiments" / "reactive_real_full_lrb.json").read_text())
    for r in rows:
        t0 = next(x for x in seed0["traces"][r["trace"]]["rows"] if abs(x["cache_frac"] - r["cache_frac"]) < 1e-9)
        for a in ("lecar", "cacheus"):
            assert abs(100 * t0[a] / t0["belady"] - r["seeds"][a]["seed0"]) < 0.01, (r["trace"], a)
    out = {"config": {"traces": TRACES, "cache_fracs": list(FRACS), "seeds": list(SEEDS),
                      "ghost_mults": list(GHOSTS), "metric": "percent of Belady's hit rate",
                      "sketch": "Count-Min, 4 rows, width next pow2 >= C, 4-bit, halved every 10*C accesses"},
           "registered": reg, "rows": rows,
           "summary": {"max_seed_spread_pts": max(r["seeds"][a]["max"] - r["seeds"][a]["min"]
                                                  for r in rows for a in ("lecar", "cacheus")),
                       "max_lead_perfect": max(r["lead_over_pure_perfect"] for r in rows),
                       "max_lead_ghost1": max(r["lead_over_pure_ghost1"] for r in rows),
                       "max_abs_sketch_change": max(abs(r["sketch_minus_exact"]) for r in rows)}}
    (ROOT / "experiments" / "baseline_fairness.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"registered": reg, "summary": out["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
