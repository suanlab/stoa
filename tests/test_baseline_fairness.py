"""The bounded-ghost LFU and the sketch W-TinyLFU of run_baseline_fairness.py (notebook BS)."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_baseline_fairness as bf  # noqa: E402
from stoa.eval.online import simulate_fast  # noqa: E402
from stoa.modern import simulate_wtinylfu  # noqa: E402


class _WL:
    def __init__(self, seq):
        self.accesses = [(i, x) for i, x in enumerate(seq)]
        self.items = sorted(set(seq))


def _zipf(n=4000, k=300, seed=1):
    rng = random.Random(seed)
    w = [1 / (i + 1) for i in range(k)]
    return _WL([f"b{rng.choices(range(k), w)[0]}" for _ in range(n)])


def test_unbounded_ghost_is_perfect_lfu():
    wl = _zipf()
    for s in (5, 20, 60):
        assert bf.lfu_bounded(wl, s, 10 ** 6) == simulate_fast(wl, "h2o", s).hit_rate


def test_zero_ghost_does_no_better_than_perfect_lfu_here():
    wl = _zipf()
    assert bf.lfu_bounded(wl, 20, 0) <= bf.lfu_bounded(wl, 20, 10 ** 6)


def test_sketch_agrees_when_the_cache_holds_everything():
    # A smoke test of the sketch path: with every block resident, admission never decides anything.
    rng = random.Random(3)
    wl = _WL([f"b{rng.randrange(12)}" for _ in range(3000)])
    s = 64
    assert abs(bf.wtinylfu_sketch(wl, s) - simulate_wtinylfu(wl, s).hit_rate) < 1e-12
