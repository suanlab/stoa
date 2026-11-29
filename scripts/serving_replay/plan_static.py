#!/usr/bin/env python3
"""Static host-tier placements for the in-stack move replay (notebook BR), and a simulation to register a
prediction before the runs.

The paper's online result bills moves additively; this replays the question inside vLLM, on the host tier of
its offloading connector (vLLM's GPU prefix cache stays LRU for every policy). Three host-tier policies:

  lru       the stock connector: store every block, evict by recency (the multi-tier recency of section 8.1)
  static    the frequency heuristic: at the split (the end of the warm-up), rank the blocks seen before it by
            their prefix access count (ties in first-appearance order) and the blocks created after it in
            arrival order behind them; admit the first C into the host tier and never evict
  prior     the estimated prior of section 5.4: blocks seen three or more times, then new blocks, then those
            seen twice, then once; first C admitted, never evicted

The trace's 16-token hash ids are vLLM's 16-token blocks (make_workload.py maps one id to 16 tokens), so a
request's admitted block indices are the positions of its admitted hash ids. Writes PLAN.json:
{policy: {request index: [block indices]}} for `client.py --store-plan`.

  plan_static.py TRACE.jsonl PLAN.json --start 10000 --n 600 --warmup 200 --host-gb 40 [--simulate]

--simulate replays a GPU LRU of --gpu-tokens tokens over a host tier of each policy, matching a request to
its first miss, and prints the measured requests' host-hit share per policy.
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict


def plans(sl: list[dict], warm: int, cap: int) -> dict[str, set]:
    first, count = {}, {}
    for i, r in enumerate(sl):
        for h in r["hash_ids"]:
            first.setdefault(h, i)
            if i < warm:
                count[h] = count.get(h, 0) + 1
    seen = sorted((h for h in first if first[h] < warm), key=lambda h: (-count[h], first[h]))
    new = sorted((h for h in first if first[h] >= warm), key=lambda h: first[h])
    by = lambda lo, hi: [h for h in seen if lo <= count[h] <= hi]                     # noqa: E731
    order = {"static": seen + new,
             "prior": by(3, 10 ** 9) + new + by(2, 2) + by(1, 1)}
    return {k: set(v[:cap]) for k, v in order.items()}


def simulate(sl, warm, gpu_blocks, cap, admitted):
    gpu, host, hit, tot = OrderedDict(), OrderedDict(), 0, 0
    for i, r in enumerate(sl):
        n = 0
        for h in r["hash_ids"]:
            if h in gpu or h in host:
                n += h in host and h not in gpu
                if h in host and admitted is None:
                    host.move_to_end(h)
            else:
                break
        if i >= warm:
            hit, tot = hit + n, tot + len(r["hash_ids"])
        for h in r["hash_ids"]:
            gpu[h] = 1
            gpu.move_to_end(h)
            while len(gpu) > gpu_blocks:
                gpu.popitem(last=False)
            if h in host:
                continue
            if admitted is None:                         # LRU host tier: store everything, evict the oldest
                host[h] = 1
                while len(host) > cap:
                    host.popitem(last=False)
            elif h in admitted and len(host) < cap:      # static: admit the planned blocks, never evict
                host[h] = 1
    return hit / tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=10000)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--host-gb", type=float, required=True)
    ap.add_argument("--block-mib", type=float, default=2.0)       # 16 tokens of the 8B model's KV
    ap.add_argument("--gpu-tokens", type=int, default=73000)
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    rows = sorted((json.loads(line) for line in open(a.trace)), key=lambda r: r["timestamp"])
    sl = rows[a.start:a.start + a.n]
    cap = int(a.host_gb * 1024 / a.block_mib)
    P = plans(sl, a.warmup, cap)
    out = {k: {str(i): [j for j, h in enumerate(r["hash_ids"]) if h in adm] for i, r in enumerate(sl)}
           for k, adm in P.items()}
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(json.dumps({"host_blocks": cap, "admitted": {k: len(v) for k, v in P.items()}}))
    if a.simulate:
        g = a.gpu_tokens // 16
        print(json.dumps({"host_hit_share": {"lru": round(simulate(sl, a.warmup, g, cap, None), 4),
                                             **{k: round(simulate(sl, a.warmup, g, cap, v), 4) for k, v in P.items()}}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
