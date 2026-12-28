#!/usr/bin/env python3
"""Blocking toggled within one connector (notebook §BW; campaign 5, on the A100 host).

The 72.4% against -2.8% contrast of §BM compares LMCache with vLLM's offloading connector, which differ in
more than whether a save blocks. Campaign 5 adds a third connector, `serving_replay/blockstore_connector.py`
(`offblock`): the offloading connector with one change, a serial blocking save. Cells are
{offload, offblock, lmcache} x {store-all, store-none} on the traceA1200 slice with a 40 GB host tier, in
shuffled blocks, at the load levels the A6000 campaigns used, mapped to this host by a calibration rule
written before the calibration ran (`calibration` below).

`--collect DIR` reads the raw runs into experiments/blocking_toggle_a100.json:
  DIR/campaign5      NN_cpu40/<connector>_<policy>_x<rate>.{jsonl,server.log}, runs.txt (the list as run),
                     load.txt, load_trace.txt, harness.sha256
  DIR/calib_a100     the no-connector calibration ladder on this host (summary.json per rate)
  DIR/calib_a6000    the same calibration on the A6000 (the four rates of §BM)
  DIR/smoke          the serial smoke runs on this host (offload store-none, offblock store-all)
Without --collect it re-derives the summary from that file; no GPU needed.

Statistic, as in run_write_contract.py: a run's "median" is the upper median of its measured requests' time to
first token; a cell's value is the mean of its runs' medians, and its range is the spread of those medians.
The readings (validity, dose, isolated, null) were fixed on 2026-12-25 in serving_replay/campaigns/README.txt and
are applied here as written.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from run_write_contract import OFFHIT, SKIP, parse_run, pct, sha256

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "blocking_toggle_a100.json"
HERE = Path(__file__).resolve().parent / "serving_replay"
HARNESS = ("blockstore_connector.py", "run_one.sh", "client.py", "skipstore_connector.py",
           "campaigns/campaign5_a100.sh", "campaigns/campaign5_a100_runs.txt")
WARM = 400
GPU_TIER_BLOCKS = 4562               # the A6000 tier, held on this host by --num-gpu-blocks-override
LADDER_A6000 = (0.05, 0.1, 0.2, 0.35)
TARGET_RATE = 0.35                     # the A6000 rate whose calibration inflation the mapping matches
BLOCK = re.compile(r"STOA_BLOCKSTORE steps=(\d+) waits=(\d+) store_reqs=(\d+) fwd_ms=([\d.]+) save_ms=([\d.]+) "
                   r"reqs=(\d+)")
GPU_BLOCKS = re.compile(r"num_gpu_blocks is: (\d+)")


def calib_p50(d: Path) -> dict:
    return {float(re.search(r"_x([\d.]+)\.summary", f.name).group(1)): json.loads(f.read_text())["ttft_p50_ms"]
            for f in sorted(d.glob("none_store-all_x*.summary.json"))}


def mapping(a6000: dict, a100: dict) -> dict:
    """The rule of notebook BW: the A100 rate at which the calibration's median is as many times its value at
    0.05x as the A6000's is at 0.35x, interpolated linearly in the logarithm of both between the bracketing
    ladder points; k = that rate / 0.35, to two significant figures."""
    target = a6000[TARGET_RATE] / a6000[0.05]
    infl = {s: a100[s] / a100[0.05] for s in sorted(a100)}
    pts = sorted(infl.items())
    r = None
    for (s0, f0), (s1, f1) in zip(pts, pts[1:]):
        if f0 < target <= f1:
            w = (math.log(target) - math.log(f0)) / (math.log(f1) - math.log(f0))
            r = math.exp(math.log(s0) + w * (math.log(s1) - math.log(s0)))
            break
    assert r is not None, "the ladder does not bracket the target inflation"
    k = r / TARGET_RATE
    k2 = float(f"{k:.2g}")
    return {"a6000_p50_ms": {str(s): a6000[s] for s in LADDER_A6000},
            "a6000_inflation": {str(s): round(a6000[s] / a6000[0.05], 3) for s in LADDER_A6000},
            "a100_p50_ms": {str(s): a100[s] for s in sorted(a100)},
            "a100_inflation": {str(s): round(f, 3) for s, f in pts},
            "target_inflation": round(target, 3), "rate_at_target": round(r, 4), "k_exact": round(k, 4), "k": k2}


def parse(stem: Path) -> dict:
    run = parse_run(stem, WARM)
    conn = run["connector"]
    log = Path(f"{stem}.server.log").read_text(errors="ignore")
    run["gpu_blocks"] = int(GPU_BLOCKS.search(log).group(1))
    if conn == "offblock":
        lines = [tuple(float(x) for x in m) for m in BLOCK.findall(log)]
        # cumulative, every 100 steps; the warm-up's share is the last line before the scheduler had looked up
        # more than the warm-up's requests
        before = [x for x in lines if x[5] <= WARM]
        base, last = (before[-1] if before else (0,) * 6), lines[-1]
        run["blocking"] = {"waits": int(last[1] - base[1]), "store_reqs": int(last[2] - base[2]),
                           "fwd_ms": round(last[3] - base[3], 1), "save_ms": round(last[4] - base[4], 1),
                           "waits_total": int(last[1]), "save_ms_total": last[4]}
    return run


def load_marks(text: str) -> tuple[dict, dict]:
    """Run number -> (epoch, 1-min load) at a run's start and end, from the launcher's load.txt. The start line
    carries the run-list columns before the word "start" (ten of them on the A6000 launcher, eleven here), so
    the fields are found from that word, not by position (notebook BW, defect on collection)."""
    start, end = {}, {}
    for line in text.split("\n"):
        f = line.split()
        if "start" in f:
            i = f.index("start")
            start[int(f[0])] = (int(f[i + 1]), float(f[i + 2]))
        elif len(f) == 6 and f[1] == "end":
            end[int(f[0])] = (int(f[2]), float(f[3]))
    return start, end


def collect(d: Path) -> None:
    c5 = d / "campaign5"
    assert (c5 / "runs.txt").read_bytes() == (HERE / "campaigns" / "campaign5_a100_runs.txt").read_bytes()
    asrun = dict(reversed(x.split()) for x in (c5 / "harness.sha256").read_text().strip().split("\n"))
    harness = {n: sha256(HERE / n) for n in HARNESS}
    for n, h in harness.items():
        assert asrun[n.split("/")[-1]] == h, f"{n}: the committed file is not the one that ran"
    cal = mapping(calib_p50(d / "calib_a6000"), calib_p50(d / "calib_a100"))
    # load.txt: "N CAP CONN POLICY blockB A6000_RATE start EPOCH L1 L5 L15" / "N end EPOCH L1 L5 L15";
    # load_trace.txt: "EPOCH L1 L5 L15 GPU_MIB GPU_PROCS" every 30 s. A run is excluded if any sample during it
    # shows a 1-min load above 64 (half the host's cores) or more than one process on the GPU (notebook BW).
    start, end = load_marks((c5 / "load.txt").read_text())
    trace = [(int(f[0]), float(f[1]), int(f[5])) for f in
             (x.split() for x in (c5 / "load_trace.txt").read_text().split("\n")) if len(f) == 6]
    runs, failed = {}, []
    for n, line in enumerate((c5 / "runs.txt").read_text().split("\n"), 1):
        if not line.strip():
            continue
        cap, conn, pol, sp, wl, blk, a6 = line.split()
        stem = c5 / f"{n:02d}_cpu{cap}" / f"{conn}_{pol}_x{sp}"
        key = str(stem.relative_to(d))
        if not Path(f"{stem}.jsonl").exists() or n not in end:
            failed.append({"run": key})
            continue
        t0, t1 = start[n][0], end[n][0]
        during = [(lo, pr) for ts, lo, pr in trace if t0 <= ts <= t1]
        load = {"before": start[n][1], "after": end[n][1], "max_during": max(lo for lo, _ in during),
                "max_gpu_procs": max(pr for _, pr in during),
                "excluded": max(lo for lo, _ in during) > 64 or max(pr for _, pr in during) > 1}
        runs[key] = parse(stem)
        assert runs[key]["gpu_blocks"] == GPU_TIER_BLOCKS, f"{key}: GPU tier of {runs[key]['gpu_blocks']} blocks"
        assert math.isclose(float(sp), float(a6) * cal["k"], abs_tol=1e-9), f"{key}: rate is not k x {a6}"
        # wall_s is the client's: its first scheduled send to its last response, warm-up included
        runs[key].update({"host_tier_gb": int(cap), "block": int(blk), "a6000_rate": float(a6), "load": load,
                          "wall_s": json.loads(Path(f"{stem}.summary.json").read_text())["wall_s"],
                          "launcher_wall_s": t1 - t0})
    smoke = {}
    for f in sorted((d / "smoke").glob("*.summary.json")):
        s = json.loads(f.read_text())
        log = f.with_name(f.name.replace(".summary.json", ".server.log")).read_text(errors="ignore")
        b = BLOCK.findall(log)
        smoke[f.name.replace(".summary.json", "")] = {
            "wall_s": s["wall_s"], "p50_ms": s["ttft_p50_ms"], "errors": s["errors"],
            "stored_gpu_blocks": int(SKIP.findall(log)[-1]),
            "host_hit_tokens": int(OFFHIT.findall(log)[-1][3]),
            "waits": int(b[-1][1]) if b else None, "save_ms": float(b[-1][4]) if b else None}
    wl = d / "traceA1200.jsonl"
    OUT.write_text(json.dumps({
        "producer": "scripts/serving_replay/campaigns/campaign5_a100.sh on one A100 80 GB PCIe of a 4-GPU host "
                    "(EPYC 7513, driver 570.211.01; the other three GPUs idle unless a run's load record says "
                    "otherwise); assembled by run_blocking_toggle.py --collect",
        "stack": {"vllm": "0.11.0", "lmcache": "0.3.9", "torch": "2.8.0",
                  "model": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa4197940add57724a7707d069478df56b1",
                  "num_gpu_blocks_override": GPU_TIER_BLOCKS, "lmcache_chunk_tokens": 256, "max_model_len": 24576,
                  "environment": "the A6000 environment's site-packages, copied"},
        "harness_sha256": harness, "workload_sha256": sha256(wl), "warmup": WARM,
        "calibration": cal, "smoke": smoke, "runs": runs, "failed_runs": failed}, separators=(",", ":")) + "\n")
    print("wrote", OUT)


def summarize(d: dict) -> dict:
    k = d["calibration"]["k"]
    cells: dict = {}
    for key, r in sorted(d["runs"].items()):
        if r["load"]["excluded"]:
            continue
        t = [x for x in r["ttft_ms"] if x is not None]
        h = r["hits"]
        row = {"run": key, "block": r["block"], "p50_ms": pct(t, 0.5), "mean_ms": round(sum(t) / len(t), 3),
               "errors": r["errors"], "host_hit_share": round(h["host_hit"] / h["tokens"], 4),
               "achieved_rate_per_s": round((len(r["ttft_ms"]) + d["warmup"]) / r["wall_s"], 3),
               "max_send_lag_s": r["max_send_lag_s"], "store_ms_per_request": None}
        if "lmcache_store" in r:
            row["store_ms_per_request"] = round(r["lmcache_store"]["ms_measured"] / len(r["ttft_ms"]), 2)
        if "blocking" in r:
            row["store_ms_per_request"] = round(r["blocking"]["save_ms"] / len(r["ttft_ms"]), 2)
            row["waits"] = r["blocking"]["waits"]
        cells.setdefault((r["a6000_rate"], r["connector"], r["policy"]), []).append(row)

    def cell(rate, conn, pol):
        v = cells[(rate, conn, pol)]
        p = [x["p50_ms"] for x in v]
        return {"runs": len(v), "p50_ms": p, "mean_p50_ms": round(sum(p) / len(p), 1),
                "range_ms": round(max(p) - min(p), 1)}

    def rise(rate, conn):
        a, n = cell(rate, conn, "store-all"), cell(rate, conn, "store-none")
        return {"ms": round(a["mean_p50_ms"] - n["mean_p50_ms"], 1),
                "pct": round(100 * (a["mean_p50_ms"] / n["mean_p50_ms"] - 1), 1),
                "larger_range_ms": max(a["range_ms"], n["range_ms"]), "runs": [n["runs"], a["runs"]]}

    def dose(rate, conn):
        v = [x["store_ms_per_request"] for x in cells[(rate, conn, "store-all")]]
        return round(sum(v) / len(v), 2)

    out = {"k": k, "cells": [{"a6000_rate": c[0], "rate": round(c[0] * k, 4), "connector": c[1], "policy": c[2],
                              **cell(*c), "host_hit_share": [x["host_hit_share"] for x in v],
                              "store_ms_per_request": [x["store_ms_per_request"] for x in v],
                              "achieved_rate_per_s": [x["achieved_rate_per_s"] for x in v],
                              "max_send_lag_s": max(x["max_send_lag_s"] for x in v),
                              "errors": sum(x["errors"] for x in v)}
                             for c, v in sorted(cells.items())],
           "excluded_runs": sorted(key for key, r in d["runs"].items() if r["load"]["excluded"])}
    R = 0.35
    if all((R, c, p) in cells for c in ("offload", "offblock", "lmcache") for p in ("store-all", "store-none")):
        ob_none, of_none = cell(R, "offblock", "store-none"), cell(R, "offload", "store-none")
        gap = abs(ob_none["mean_p50_ms"] - of_none["mean_p50_ms"])
        waits = min(x["waits"] for x in cells[(R, "offblock", "store-all")])
        valid = gap <= max(ob_none["range_ms"], of_none["range_ms"]) and waits > 0
        rb, rl, ro = rise(R, "offblock"), rise(R, "lmcache"), rise(R, "offload")
        db, dl = dose(R, "offblock"), dose(R, "lmcache")
        isolated = rb["ms"] > rb["larger_range_ms"]
        ratio = db / dl
        reading = ("invalid" if not valid else "isolated" if isolated else
                   "null: blocking is not what separates the connectors" if ratio >= 0.5 else
                   "null: says nothing about LMCache's rise" if ratio < 0.25 else "null: neither conclusion")
        out["readings"] = {
            "validity": {"offblock_none_ms": ob_none, "offload_none_ms": of_none, "gap_ms": round(gap, 1),
                         "min_waits": waits, "holds": valid},
            "dose_ms_per_request": {"offblock": db, "lmcache": dl, "ratio": round(ratio, 3)},
            "rise": {"offblock": rb, "lmcache": rl, "offload": ro},
            "rise_per_ms_of_dose": {"offblock": round(rb["ms"] / db, 2), "lmcache": round(rl["ms"] / dl, 2)},
            "reading": reading}
    # descriptive: store-all over store-none against the offered rate
    rates = sorted({c[0] for c in cells})
    out["sweep"] = [{"a6000_rate": r, "rate": round(r * k, 4),
                     **{c: rise(r, c) for c in ("offload", "offblock", "lmcache")
                        if (r, c, "store-all") in cells and (r, c, "store-none") in cells},
                     # offblock store-none is run at 0.35x only; elsewhere its store-all is set against the stock
                     # connector's store-none, which the validity reading compares it with at 0.35x
                     **({"offblock_vs_offload_none": {
                         "ms": round(cell(r, "offblock", "store-all")["mean_p50_ms"]
                                     - cell(r, "offload", "store-none")["mean_p50_ms"], 1),
                         "pct": round(100 * (cell(r, "offblock", "store-all")["mean_p50_ms"]
                                             / cell(r, "offload", "store-none")["mean_p50_ms"] - 1), 1)}}
                        if (r, "offblock", "store-all") in cells and (r, "offload", "store-none") in cells else {})}
                    for r in rates]
    return out


def main() -> int:
    if "--collect" in sys.argv:
        collect(Path(sys.argv[sys.argv.index("--collect") + 1]))
    d = json.loads(OUT.read_text())
    d["summary"] = summarize(d)
    OUT.write_text(json.dumps(d, separators=(",", ":")) + "\n")
    s = d["summary"]
    for c in s["cells"]:
        print(f"{c['a6000_rate']:>6} {c['connector']:<8} {c['policy']:<10} runs {c['runs']} "
              f"p50 {c['mean_p50_ms']:>8.1f} range {c['range_ms']:>7.1f} store ms/req {c['store_ms_per_request']}")
    print(json.dumps({x: s.get(x) for x in ("readings", "sweep", "excluded_runs")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
