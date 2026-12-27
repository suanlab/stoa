#!/usr/bin/env python3
"""Store admission replayed inside a serving stack, under two write-path contracts (notebook §BM).

The additive model prices a store as a per-request constant. Whether that constant is what a request pays
depends on the connector's write path:

  blocking   LMCache 0.3.9 in-process (`LMCacheConnectorV1`): `wait_for_save` blocks the step until the
             KV is saved to host memory
  async      vLLM 0.11's `OffloadingConnector`: the store is submitted with `transfer_async` and the step
             goes on

`serving_replay/matrix.sh` replays a slice of the Bailian traceA trace open-loop against a fresh vLLM
server per run, with one of three per-request store policies (store-all; oracle: skip the store of a
request that creates no block read again later in the slice; store-none), and records each request's
time to first token. `--collect DIR` reads those runs (DIR/stage1_cpu40, DIR/stage2_cpu120,
DIR/stage2_cpu40, and the two workload files, for their digests) into experiments/write_contract_a6000.json:
per-request TTFTs of the measured requests, LMCache's logged store costs, and per-request hit tokens from
both connectors' logs. DIR/tiers holds measure_serving_tiers.py's runs on the same GPU (none.json,
cpu.json, and cpu.log for LMCache's logged costs), the host's per-block prices as §BE derived them for
the A100. DIR/sglang holds SGLang 0.5.10.post1 HiCache runs (cpu0: no HiCache; cpu40, cpu120: host tier
size) of its three write policies, and DIR/rep the replicates at 120 GB and 0.35x (SGLang pairs, one more run
of each vLLM cell, and SGLang pairs with cudaMemcpy transfers). SGLang reports one cached-token count per
request (GPU and host together), read from the response's usage. Without --collect it re-derives the summary
from that file; no GPU needed.

Hit tokens per request are the GPU-local prefix hit and the host-tier hit at the request's last lookup:
LMCache logs both ("LMCache hit tokens", "need to load"); the offloading connector logs them through
`serving_replay/skipstore_connector.py` (STOA_HITS), cumulatively every 100 scheduler calls, so the last line
can miss the last few requests of a run (at most 9 of 800 here): `hits.reqs` against the measured count is its
coverage, and shares are over the covered requests. Stores carry no request id, so LMCache's store time
is counted from the first measured request's lookup on (a few warm-up requests may still be in flight).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "write_contract_a6000.json"
STAGES = {"stage1_cpu40": (1, 40, "traceA1200", 400), "stage2_cpu120": (2, 120, "traceA600", 200),
          "stage2_cpu40": (2, 40, "traceA600", 200)}
TS = r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+)\] LMCache INFO:\S* "
STORE = re.compile(TS + r"Stored (\d+) out of total \d+ tokens.*?cost ([\d.]+) ms")
LOOKUP = re.compile(TS + r"Reqid: (\S+), Total tokens (\d+), LMCache hit tokens: (\d+), need to load: (-?\d+)")
OFFHIT = re.compile(r"STOA_HITS reqs=\d+ measured_reqs=(\d+) measured_tokens=(\d+) measured_gpu_hit=(\d+) "
                    r"measured_host_hit=(\d+)")
SKIP = re.compile(r"STOA_SKIPSTORE calls=\d+ store_jobs=\d+ stored_gpu_blocks=(\d+) skipped_reqs=\d+")
STATIC = re.compile(r"STOA_STATIC stored=(\d+) skipped_full=(\d+) admitted_known=(\d+)")
CLIENT_BM = "e43f13494e7dac4925debc8ed6739356797661125b2d8553fc4dac396de78b2f"
# run_one.sh as campaign 4 ran it (git 00f2887); campaign 5 added a connector case and a block-count setting
RUN_ONE_C4 = "47104bd7f74d2e902038aa319343c36170aee98bdafd87eb2b3f66f56ab503ed"
HARNESS_C4 = ("client.py", "skipstore_connector.py", "staticstore_connector.py", "plan_static.py", "run_one.sh",
              "campaigns/campaign4.sh", "campaigns/campaign4_runs.txt")
HARNESS = ("client.py", "skipstore_connector.py", "make_workload.py", "client_sgl.py")
SGL_POLICIES = ("write_through", "write_through_selective", "write_back")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_run(stem: Path, warm: int) -> dict:
    conn, policy, speed = re.match(r"(\w+)_([\w-]+)_x([\d.]+)$", stem.name).groups()
    recs = [json.loads(line) for line in open(f"{stem}.jsonl")]
    log = Path(f"{stem}.server.log").read_text(errors="ignore")
    run = {"connector": conn, "policy": policy, "speed": float(speed),
           "ttft_ms": [r["ttft_ms"] for r in recs if not r["warmup"]],   # None: the request failed
           "errors": sum(1 for r in recs if r["err"]), "hits": None,
           "max_send_lag_s": max(r["lag_s"] for r in recs)}
    if conn == "lmcache":
        looks = LOOKUP.findall(log)
        first, last = {}, {}
        for ts, rid, tot, hit, need in looks:
            first.setdefault(rid, ts)
            last[rid] = (int(tot), int(hit), int(need))
        order = sorted(first, key=first.get)
        t0 = first[order[warm]]
        meas = [last[r] for r in order[warm:]]
        stores = [(int(n), float(c)) for ts, n, c in STORE.findall(log) if ts >= t0]
        run["lmcache_store"] = {"ms_measured": round(sum(c for _, c in stores), 3), "stores": len(stores),
                                "tokens": sum(n for n, _ in stores)}
        run["hits"] = {"reqs": len(meas), "tokens": sum(m[0] for m in meas),
                       "gpu_hit": sum(m[1] - m[2] for m in meas), "host_hit": sum(max(m[2], 0) for m in meas)}
    elif conn in ("offload", "offblock", "offstatic"):  # offblock: run_blocking_toggle.py
        n, tok, g, h = map(int, OFFHIT.findall(log)[-1])
        run["hits"] = {"reqs": n, "tokens": tok, "gpu_hit": g, "host_hit": h}
        run["offload_stored_gpu_blocks"] = int(SKIP.findall(log)[-1])
        if conn == "offstatic":                        # staticstore_connector.py: host blocks stored / refused full
            s, full, adm = map(int, STATIC.findall(log)[-1])
            run["static_host"] = {"stored": s, "skipped_full": full, "admitted_known": adm}
    return run


def parse_sgl(stem: Path) -> dict:
    recs = [json.loads(line) for line in open(f"{stem}.jsonl")]
    meas = [r for r in recs if not r["warmup"]]
    ok = [r for r in meas if r["ttft_ms"] is not None]
    return {"ttft_ms": [r["ttft_ms"] for r in meas], "errors": sum(1 for r in recs if r["err"]),
            "max_send_lag_s": max(r["lag_s"] for r in recs),
            "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in ok),
            "cached_tokens": sum(r["cached_tokens"] or 0 for r in ok)}


def plan_composition(c4: Path) -> dict:
    """What the campaign4 plans admit (plan_static.py on the same slice): the warm-up's visible blocks by count,
    how many new blocks each plan admits, and whether a plan needs the number of later arrivals to be built."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "serving_replay"))
    import plan_static
    rows = sorted((json.loads(line) for line in open(ROOT / "data" / "bailian_qwen_traceA_blksz_16.jsonl")),
                  key=lambda r: r["timestamp"])
    sl, warm = rows[10000:10600], 200
    first, count = {}, {}
    for i, r in enumerate(sl):
        for h in r["hash_ids"]:
            first.setdefault(h, i)
            if i < warm:
                count[h] = count.get(h, 0) + 1
    seen = [h for h in first if first[h] < warm]
    new = [h for h in first if first[h] >= warm]
    c3 = sum(1 for h in seen if count[h] >= 3)
    out = {"visible_blocks": len(seen), "visible_seen_once": sum(1 for h in seen if count[h] == 1),
           "visible_seen_3plus": c3, "new_blocks": len(new), "host": {}}
    for gb in (40, 120):
        cap = int(gb * 1024 / 2.0)
        P = plan_static.plans(sl, warm, cap)
        plan = {k: {str(i): [j for j, h in enumerate(r["hash_ids"]) if h in adm] for i, r in enumerate(sl)}
                for k, adm in P.items()}
        assert plan == json.loads((c4 / f"plan_static_{gb}.json").read_text()), "the plan that ran is not reproduced"
        newset = set(new)
        out["host"][str(gb)] = {
            "slots": cap, "sha256": sha256(c4 / f"plan_static_{gb}.json"),
            "static_new_admitted": len(P["static"] & newset), "prior_new_admitted": len(P["prior"] & newset),
            # the prior ranks counts 2 and 1 behind every new block, so admitting any of them fixes how many new
            # blocks arrive in the window: hindsight on the number of arrivals
            "prior_low_count_admitted": max(0, cap - c3 - len(new))}
    return out


def collect(d: Path) -> None:
    runs = {}
    for stage, (_s, _cap, _wl, warm) in STAGES.items():
        for f in sorted((d / stage).glob("*.jsonl")):
            stem = f.with_suffix("")
            runs[f"{stage}/{stem.name}"] = parse_run(stem, warm)
    workloads = {}
    for name in ("traceA1200", "traceA600", "coder600"):
        rows = [json.loads(line) for line in open(d / f"{name}.jsonl")]
        meas = [r for r in rows if not r["warmup"]]
        src = ROOT / "data" / ("bailian_qwen_coder_blksz_16.jsonl" if name.startswith("coder") else
                               "bailian_qwen_traceA_blksz_16.jsonl")
        workloads[name] = {"source": src.name, "source_sha256": sha256(src),
                           "sha256": sha256(d / f"{name}.jsonl"), "requests": len(rows), "warmup": len(rows) - len(meas),
                           "span_s": round(rows[-1]["t"] - rows[0]["t"], 1),
                           "oracle_store_share_measured": round(sum(r["store_oracle"] for r in meas) / len(meas), 4)}
    for f in sorted((d / "sglang").glob("cpu*/sgl_*.jsonl")) + sorted((d / "rep").glob("*/sgl_*.jsonl")):
        stem = f.with_suffix("")
        runs[str(stem.relative_to(d))] = parse_sgl(stem)
    for f in sorted((d / "rep").glob("vllm_*/*.jsonl")):
        stem = f.with_suffix("")
        runs[str(stem.relative_to(d))] = parse_run(stem, 200)
    for f in sorted((d / "rep").glob("stage1_r*/*.jsonl")):     # traceA1200: 400 warm-up requests
        stem = f.with_suffix("")
        runs[str(stem.relative_to(d))] = parse_run(stem, 400)
    # repeat campaigns in a seeded shuffled order: line n of runs.txt (CPU_GB CONNECTOR POLICY SPEED WORKLOAD)
    # ran in directory NN_cpuCPU_GB; a run whose server never came up left no records
    failed = []
    for camp in ("campaign", "campaign2", "campaign3"):
        for n, line in enumerate((d / camp / "runs.txt").read_text().split("\n"), 1):
            if not line.strip():
                continue
            cap, conn, pol, sp, wl = line.split()
            stem = d / camp / f"{n:02d}_cpu{cap}" / f"{conn}_{pol}_x{sp}"
            key = str(stem.relative_to(d))
            if not Path(f"{stem}.jsonl").exists():
                failed.append({"run": key, "workload": wl[:-6], "host_tier_gb": int(cap)})
                continue
            runs[key] = parse_run(stem, 400 if wl == "traceA1200.jsonl" else 200)
            runs[key].update({"workload": wl[:-6], "host_tier_gb": int(cap)})
    # campaign4 (notebook BR): moving against static host tiers inside vLLM, in blocks of {lru, static, prior}
    # run back to back; runs.txt adds a block id, load.txt the host's load average before each run. Kept out
    # of the pooled cells: the host was shared and loaded, so only comparisons within a block are used.
    c4 = d / "campaign4"
    here = Path(__file__).resolve().parent / "serving_replay"
    c4_harness, c4_plans = None, None
    if c4.exists():
        assert (c4 / "runs.txt").read_bytes() == (here / "campaigns" / "campaign4_runs.txt").read_bytes()
        c4_harness = {n: RUN_ONE_C4 if n == "run_one.sh" else sha256(here / n) for n in HARNESS_C4}
        c4_plans = plan_composition(c4)
        # load.txt: "N CAP CONN POLICY blockB start EPOCH L1 L5 L15" before a run, "N end EPOCH L1 L5 L15" after;
        # load_trace.txt: "EPOCH L1 L5 L15 GPU1_MIB" every 30 s. Registered exclusion rule (notebook BR): a run is
        # excluded if any sample during it has a 1-min load above 20.
        start, end = {}, {}
        for line in (c4 / "load.txt").read_text().split("\n"):
            f = line.split()
            if len(f) == 10 and f[5] == "start":
                start[int(f[0])] = (int(f[6]), float(f[7]))
            elif len(f) == 6 and f[1] == "end":
                end[int(f[0])] = (int(f[2]), float(f[3]))
        trace = [(int(f[0]), float(f[1])) for f in (x.split() for x in (c4 / "load_trace.txt").read_text().split("\n"))
                 if len(f) == 5]
        load = {}
        for n, (t0, l0) in start.items():
            t1 = end.get(n, (None, None))[0]
            during = [l for ts, l in trace if t0 <= ts <= (t1 or t0)]
            load[n] = {"before": l0, "after": end.get(n, (None, None))[1], "max_during": max(during, default=None),
                       "excluded": t1 is None or max(during, default=99) > 20}
        for n, line in enumerate((c4 / "runs.txt").read_text().split("\n"), 1):
            if not line.strip():
                continue
            cap, conn, pol, sp, wl, blk = line.split()
            stem = c4 / f"{n:02d}_cpu{cap}" / f"{conn}_{pol}_x{sp}"
            key = str(stem.relative_to(d))
            if not Path(f"{stem}.jsonl").exists():
                failed.append({"run": key, "workload": wl[:-6], "host_tier_gb": int(cap)})
                continue
            runs[key] = parse_run(stem, 200)
            runs[key].update({"workload": wl[:-6], "host_tier_gb": int(cap), "campaign": "campaign4",
                              "block": int(blk), "load": load.get(n)})
    tiers = {m: json.loads((d / "tiers" / f"{m}.json").read_text()) for m in ("none", "cpu")}
    for t in tiers.values():
        t.pop("lmcache_env", None)
    tlog = (d / "tiers" / "cpu.log").read_text(errors="ignore")
    logged = {k: [float(m.group(2)) for m in pat.finditer(tlog) if m.group(1) == "8192"]
              for k, pat in (("cpu_retrieve_ms_8192", re.compile(r"Retrieved (\d+) out of \d+ required tokens.*?cost "
                                                                 r"([\d.]+) ms")),
                             ("cpu_store_ms_8192", re.compile(r"Stored (\d+) out of total \d+ tokens.*?cost ([\d.]+) ms")))}
    OUT.write_text(json.dumps({
        "producer": "scripts/serving_replay/matrix.sh on one RTX A6000 48 GB (PCIe Gen3 x16, driver 570.133.07; "
                    "GPU 0 of the same host ran another vLLM server at full utilisation throughout); "
                    "assembled by run_write_contract.py --collect",
        "stack_sglang": {"sglang": "0.5.10.post1", "torch": "2.9.1+cu128", "flashinfer": "0.6.7.post3",
                         "max_total_tokens": 73000, "page_size": 1, "attention_backend": "flashinfer",
                         "hicache_io_backend": "kernel (rep/io_direct: direct)", "chunked_prefill_size": 4096},
        "stack": {"vllm": "0.11.0", "lmcache": "0.3.9", "torch": "2.8.0",
                  "model": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa4197940add57724a7707d069478df56b1",
                  "gpu_memory_utilization": 0.53, "lmcache_chunk_tokens": 256, "max_model_len": 24576},
        # byte-identical to what ran; run_one.sh as run (e434a43f...) differed from the committed one only in
        # defaulting STOA_ENV / STOA_HF to the GPU host's paths
        # client.py is the campaign4 version; campaigns 1-3 and the stages ran the one before it gained the static
        # and prior policies and --store-plan (git 3779545, sha256 below), with the other three files unchanged
        "harness_sha256": {n: sha256(here / n) for n in HARNESS},
        "harness_sha256_before_campaign4": {"client.py": CLIENT_BM},
        "harness_sha256_campaign4": c4_harness,
        "campaign4_plans": c4_plans,
        "stages": {k: {"stage": s, "host_tier_gb": cap, "workload": wl, "warmup": w}
                   for k, (s, cap, wl, w) in STAGES.items()},
        "workloads": workloads, "runs": runs,
        # all on vLLM's offloading connector with a 160 GB host tier: the engine died while allocating its
        # pinned CPU tensors (the same configuration ran at 120 GB); rerun at 120 GB for both connectors
        "failed_runs": failed,
        "tier_probe": {"runs": tiers, "lmcache_logged": logged},
        # nsys over 60 s of the measured period, 120 GB, traceA600 at 0.35x (serving_replay/profile_sgl.sh,
        # profile_overlap.py)
        "sglang_profile": json.loads((d / "prof" / "overlap.json").read_text())}, separators=(",", ":")) + "\n")
    print("wrote", OUT)


def pct(v: list[float], q: float) -> float:
    """Nearest-rank quantile, upper: the median of 400 values is the 201st, not the mean of the 200th and 201st.
    Every "median" of this artifact and of the paper's serving replays is this one; the midpoint median moves
    the campaign4 comparison by 0.1 point (static against lru at 40 GB: -19.4% for -19.5%)."""
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def summarize(d: dict) -> dict:
    rows = {}
    for key, r in d["runs"].items():
        stage = key.split("/")[0]
        if stage not in STAGES:
            continue
        t = [x for x in r["ttft_ms"] if x is not None]
        h = r["hits"]
        rows[(stage, r["connector"], r["policy"], r["speed"])] = {
            "p50_ms": pct(t, 0.5), "p90_ms": pct(t, 0.9), "p99_ms": pct(t, 0.99), "measured": len(t),
            "errors": r["errors"],
            "host_hit_share": round(h["host_hit"] / h["tokens"], 4) if h else None,
            "gpu_hit_share": round(h["gpu_hit"] / h["tokens"], 4) if h else None,
            "store_ms_per_request": round(r["lmcache_store"]["ms_measured"] / len(r["ttft_ms"]), 2)
            if "lmcache_store" in r else None,
            "offload_stored_gpu_blocks": r.get("offload_stored_gpu_blocks"),
            "hit_coverage": round(h["reqs"] / len(r["ttft_ms"]), 4) if h else None}
    g = lambda *k: rows[k]                                                          # noqa: E731

    def gain(stage, conn, speed, base="store-all", alt="oracle"):
        a, o = g(stage, conn, base, speed)["p50_ms"], g(stage, conn, alt, speed)["p50_ms"]
        return {"ms": round(a - o, 1), "pct": round(100 * (a - o) / a, 1)}

    out = {"rows": [{"stage": k[0], "connector": k[1], "policy": k[2], "speed": k[3], **v}
                    for k, v in sorted(rows.items())]}
    # the contract alone: storing everything vs storing nothing, at (almost) equal hits
    # (pct of store-none's p50: how much storing everything adds)
    out["store_all_minus_store_none"] = {
        f"{c}@{s}": {"ms": round(g("stage1_cpu40", c, "store-all", s)["p50_ms"]
                                 - g("stage1_cpu40", c, "store-none", s)["p50_ms"], 1),
                     "pct": round(100 * (g("stage1_cpu40", c, "store-all", s)["p50_ms"]
                                         / g("stage1_cpu40", c, "store-none", s)["p50_ms"] - 1), 1)}
        for c in ("lmcache", "offload") for s in (0.35, 0.2)}
    out["oracle_gain"] = {f"{st}/{c}@{s}": gain(st, c, s) for st in STAGES for c in ("lmcache", "offload")
                          for s in ((0.35, 0.2, 0.1) if st == "stage1_cpu40" else (0.35, 0.2))}
    saved = {f"{st}@{s}": round(g(st, "lmcache", "store-all", s)["store_ms_per_request"]
                                - g(st, "lmcache", "oracle", s)["store_ms_per_request"], 2)
             for st in STAGES for s in ((0.35, 0.2, 0.1) if st == "stage1_cpu40" else (0.35, 0.2))}
    out["lmcache_store_ms_saved_per_request"] = saved
    og = out["oracle_gain"]
    # registered predictions (notebook §BM; research notes 2026-11-16 and 2026-11-21, before the runs)
    out["checks"] = {
        "b_blocking_gain_exceeds_store_saved": all(og[f"{k.split('@')[0]}/lmcache@{k.split('@')[1]}"]["ms"] >= v
                                                   for k, v in saved.items()),
        "b_blocking_gain_grows_with_load": all(
            og[f"{st}/lmcache@0.35"]["ms"] > og[f"{st}/lmcache@0.2"]["ms"] for st in STAGES),
        "c_async_within_5pct_at_120gb": all(abs(og[f"stage2_cpu120/offload@{s}"]["pct"]) < 5 for s in (0.35, 0.2)),
        "c_prime_async_oracle_faster_at_40gb": all(og[f"{st}/offload@{s}"]["ms"] > 0 for st in
                                                   ("stage1_cpu40", "stage2_cpu40") for s in (0.35, 0.2)),
        "blocking_gain_exceeds_async_gain_at_40gb": all(
            og[f"{st}/lmcache@{s}"]["ms"] > og[f"{st}/offload@{s}"]["ms"] for st in ("stage1_cpu40", "stage2_cpu40")
            for s in (0.35, 0.2)),
        # the host-hit token counts are identical; the shares differ only where a run's last STOA_HITS line
        # covers fewer requests (offload at 0.2x: 397 of 400, 0.1220 against 0.1215)
        "equal_host_hits_at_120gb": all(d["runs"][f"stage2_cpu120/{c}_store-all_x{s}"]["hits"]["host_hit"]
                                        == d["runs"][f"stage2_cpu120/{c}_oracle_x{s}"]["hits"]["host_hit"]
                                        for c in ("lmcache", "offload") for s in (0.35, 0.2)),
        "hit_lines_cover_98pct": all(r["hits"]["reqs"] >= 0.98 * len(r["ttft_ms"]) for r in d["runs"].values()
                                     if r.get("hits") and "reqs" in r["hits"])}
    # do the hit part (async gain at 40 GB) and the store part (blocking gain at 120 GB) add up to the
    # blocking gain at 40 GB? (at 0.35x within 5%; at 0.2x the blocking gain is larger than the sum)
    out["decomposition_stage2"] = {
        f"@{s}": {"hit_part_ms": og[f"stage2_cpu40/offload@{s}"]["ms"],
                  "store_part_ms": og[f"stage2_cpu120/lmcache@{s}"]["ms"],
                  "blocking_gain_40gb_ms": og[f"stage2_cpu40/lmcache@{s}"]["ms"]} for s in (0.35, 0.2)}
    # per 512-token block from the 8,192-token prefix, as run_serving_tiers.py derives the A100's
    tp = d["tier_probe"]
    r8, r5 = tp["runs"]["none"]["results"]["8192"], tp["runs"]["none"]["results"]["512"]
    med = lambda xs: sorted(xs)[len(xs) // 2]                                       # noqa: E731
    pb = {"recompute_ms": round((r8["recompute"]["median_ms"] - r8["gpu"]["median_ms"]) / 16, 3),
          "gpu_marginal_ms": round((r8["gpu"]["median_ms"] - r5["gpu"]["median_ms"]) / 15, 3),
          "cpu_load_ms": round(med(tp["lmcache_logged"]["cpu_retrieve_ms_8192"]) / 16, 3),
          "cpu_store_ms": round(med(tp["lmcache_logged"]["cpu_store_ms_8192"]) / 16, 3)}
    # the reuse probability above which storing a new block pays: S / (R - (g + L))
    pb["store_break_even_reuse"] = round(pb["cpu_store_ms"] / (pb["recompute_ms"] - pb["gpu_marginal_ms"]
                                                               - pb["cpu_load_ms"]), 4)
    out["per_512_token_block"] = pb

    # SGLang HiCache: p50 and cached share per (host GB, write policy, speed); the host part estimated against
    # no HiCache at the same load (same GPU pool)
    sg = {}
    for key, r in d["runs"].items():
        if not key.startswith("sglang/"):
            continue
        cap = int(key.split("/")[1][3:])
        pol, sp = key.split("/")[2][4:].rsplit("_x", 1)
        sg[(cap, pol, float(sp))] = {"p50_ms": pct([x for x in r["ttft_ms"] if x is not None], 0.5),
                                     "cached_share": r["cached_tokens"] / r["prompt_tokens"], "errors": r["errors"]}
    for (cap, pol, sp), v in sg.items():
        v["host_share_est"] = None if pol == "none" else v["cached_share"] - sg[(0, "none", sp)]["cached_share"]
    out["sglang_rows"] = [{"host_gb": k[0], "policy": k[1], "speed": k[2], **v} for k, v in sorted(sg.items())]
    rel = lambda a, b: 100 * (a - b) / b                                             # noqa: E731
    p = lambda c, q, s: sg[(c, q, s)]["p50_ms"]                                      # noqa: E731
    h = lambda c, q, s: sg[(c, q, s)]["host_share_est"]                              # noqa: E731
    # registered before the runs from a simulation of the documented semantics (a write on the second access);
    # recorded as outcomes, three of them failures
    out["sglang_registered"] = {
        "S1_selective_host_hits_below_a_fifth": {"held": all(h(120, "write_through_selective", s) * 5
                                                             <= min(h(120, q, s) for q in ("write_through", "write_back"))
                                                             for s in (0.35, 0.2))},
        "S2_selective_slower_by_5pct_at_120gb": {
            "pct": {str(s): round(rel(p(120, "write_through_selective", s), p(120, "write_through", s)), 1)
                    for s in (0.35, 0.2)}},
        "S3_write_back_penalty_grows_with_load": {
            "ms": {str(s): round(p(120, "write_back", s) - p(120, "write_through", s), 1) for s in (0.35, 0.2)}},
        "S4_host_hits_below_4pct_at_40gb": {"held": all(h(40, q, 0.35) < 0.04 for q in SGL_POLICIES)}}
    r2 = out["sglang_registered"]
    r2["S2_selective_slower_by_5pct_at_120gb"]["held"] = all(v >= 5 for v in r2["S2_selective_slower_by_5pct_at_120gb"]["pct"].values())
    m3 = r2["S3_write_back_penalty_grows_with_load"]["ms"]
    r2["S3_write_back_penalty_grows_with_load"]["held"] = m3["0.35"] > m3["0.2"] > 0

    # replicates at 120 GB, 0.35x
    def p50(key):
        return pct([x for x in d["runs"][key]["ttft_ms"] if x is not None], 0.5)
    pairs = {"kernel": [[p50("sglang/cpu120/sgl_write_through_x0.35"), p50("sglang/cpu120/sgl_write_through_selective_x0.35")]]
             + [[p50(f"rep/sgl_r{i}/sgl_write_through_x0.35"), p50(f"rep/sgl_r{i}/sgl_write_through_selective_x0.35")]
                for i in (1, 2)],
             "direct": [[p50(f"rep/io_direct/sgl_write_through_x0.35_direct_r{i}"),
                         p50(f"rep/io_direct/sgl_write_through_selective_x0.35_direct_r{i}")] for i in (1, 2)]}
    out["sglang_write_timing"] = {k: {"pairs_ms": v, "selective_faster_pct": [round(100 * (1 - b / a), 1) for a, b in v]}
                                  for k, v in pairs.items()}
    vr = {f"{c}/{q}": (g("stage2_cpu120", c, q, 0.35)["p50_ms"], p50(f"rep/vllm_r1/{c}_{q}_x0.35"))
          for c in ("lmcache", "offload") for q in ("store-all", "oracle")}
    sgr = {q: [p50(f"sglang/cpu120/sgl_{q}_x0.35")] + [p50(f"rep/sgl_r{i}/sgl_{q}_x0.35") for i in (1, 2)]
           for q in ("write_through", "write_through_selective")}
    moves = [abs(b / a - 1) for a, b in vr.values()] + [abs(x / v[0] - 1) for v in sgr.values() for x in v[1:]]
    # stage 1 at 0.35x rerun in the reverse of the original order (policy and time no longer aligned)
    s1r = {}
    if any(k.startswith("rep/stage1_r1/") for k in d["runs"]):
        cells = [("none", "store-all"), ("lmcache", "store-all"), ("lmcache", "oracle"), ("lmcache", "store-none"),
                 ("offload", "store-all"), ("offload", "oracle"), ("offload", "store-none")]
        first = {c: g("stage1_cpu40", c[0], c[1], 0.35)["p50_ms"] for c in cells}
        again = {c: p50(f"rep/stage1_r1/{c[0]}_{c[1]}_x0.35") for c in cells}
        cmp_ = lambda t, c, x, y: round(100 * (t[(c, x)] / t[(c, y)] - 1), 1)        # noqa: E731
        s1r = {"p50_ms": {f"{c[0]}/{c[1]}": [first[c], again[c]] for c in cells},
               "moves_pct": [round(100 * min(abs(again[c] / first[c] - 1) for c in cells), 1),
                             round(100 * max(abs(again[c] / first[c] - 1) for c in cells), 1)],
               "lmcache_all_over_none_pct": [cmp_(t, "lmcache", "store-all", "store-none") for t in (first, again)],
               "offload_all_over_none_pct": [cmp_(t, "offload", "store-all", "store-none") for t in (first, again)],
               "lmcache_oracle_over_all_pct": [cmp_(t, "lmcache", "oracle", "store-all") for t in (first, again)],
               "offload_oracle_over_all_pct": [cmp_(t, "offload", "oracle", "store-all") for t in (first, again)]}
    out["replicates"] = {
        "stage1_0.35_reversed_order": s1r,
        "vllm_120gb_0.35": {k: {"first_ms": a, "replicate_ms": b} for k, v in vr.items() for a, b in [v]},
        "rerun_moves_pct": [round(100 * min(moves), 1), round(100 * max(moves), 1)],
        "async_oracle_gain_pct": [round(100 * (1 - vr["offload/oracle"][i] / vr["offload/store-all"][i]), 1) for i in (0, 1)],
        "blocking_oracle_gain_pct": [round(100 * (1 - vr["lmcache/oracle"][i] / vr["lmcache/store-all"][i]), 1)
                                     for i in (0, 1)]}
    # The median of a bimodal latency (short prompts answered in ~150 ms, long ones in seconds) moves more than
    # the mean when the median falls between the modes; the registered statistic stays the median, and these
    # are reported beside it: the mean, and the median of per-request ratios (same requests, same order)
    def robust(base, alt):
        a, b = d["runs"][base]["ttft_ms"], d["runs"][alt]["ttft_ms"]
        both = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        ma, mb = sum(x for x, _ in both) / len(both), sum(y for _, y in both) / len(both)
        ratios = sorted(y / x for x, y in both)
        return {"mean_pct": round(100 * (mb / ma - 1), 1), "mean_diff_ms": round(mb - ma, 1),
                "paired_median_ratio_pct": round(100 * (ratios[len(ratios) // 2] - 1), 1)}
    S1 = "stage1_cpu40"
    rb = {"store_all_vs_none/lmcache@0.35": robust(f"{S1}/lmcache_store-none_x0.35", f"{S1}/lmcache_store-all_x0.35"),
          "store_all_vs_none/offload@0.35": robust(f"{S1}/offload_store-none_x0.35", f"{S1}/offload_store-all_x0.35")}
    for st in STAGES:
        for c in ("lmcache", "offload"):
            for sp in ((0.35, 0.2, 0.1) if st == S1 else (0.35, 0.2)):
                rb[f"oracle_vs_all/{st}/{c}@{sp}"] = robust(f"{st}/{c}_store-all_x{sp}", f"{st}/{c}_oracle_x{sp}")
    for k, base in (("first", "sglang/cpu120"), ("r1", "rep/sgl_r1"), ("r2", "rep/sgl_r2")):
        rb[f"sglang_selective_vs_write_through/{k}@0.35"] = robust(f"{base}/sgl_write_through_x0.35",
                                                                   f"{base}/sgl_write_through_selective_x0.35")
    out["robust"] = rb

    # every run of a cell, from the stages, the replicates and the campaigns
    where = {"stage1_cpu40": ("traceA1200", 40), "stage2_cpu120": ("traceA600", 120),
             "stage2_cpu40": ("traceA600", 40), "rep/vllm_r1": ("traceA600", 120), "rep/stage1_r1": ("traceA1200", 40)}
    pool = {}
    for key, r in d["runs"].items():
        if r.get("campaign") == "campaign4":
            continue
        if "workload" in r:
            wl, cap = r["workload"], r["host_tier_gb"]
        else:
            loc = next((w for w in where if key.startswith(w + "/")), None)
            if loc is None:
                continue
            wl, cap = where[loc]
        if r["connector"] == "none":
            cap = 0
        t = [x for x in r["ttft_ms"] if x is not None]
        h = r.get("hits")
        pool.setdefault((wl, cap, r["connector"], r["policy"], r["speed"]), []).append(
            {"p50_ms": pct(t, 0.5), "mean_ms": round(sum(t) / len(t), 3),
             "host_hit_share": round(h["host_hit"] / h["tokens"], 4) if h else None})
    # comparisons of cell means (each run's median, averaged over runs): pct change from base to alt
    def pc(wl, cap, conn, base, alt, sp, conn_alt=None):
        a = pool[(wl, 0 if conn == "none" else cap, conn, base, sp)]
        b = pool[(wl, 0 if (conn_alt or conn) == "none" else cap, conn_alt or conn, alt, sp)]
        ma, mb = sum(x["p50_ms"] for x in a) / len(a), sum(x["p50_ms"] for x in b) / len(b)
        return {"pct": round(100 * (mb / ma - 1), 1), "runs": [len(a), len(b)]}
    A6, A12, C6 = "traceA600", "traceA1200", "coder600"
    out["pooled"] = {
        "oracle_vs_all/traceA600/120/lmcache@0.35": pc(A6, 120, "lmcache", "store-all", "oracle", 0.35),
        "oracle_vs_all/traceA600/120/offload@0.35": pc(A6, 120, "offload", "store-all", "oracle", 0.35),
        "oracle_vs_all/traceA600/120/lmcache@0.2": pc(A6, 120, "lmcache", "store-all", "oracle", 0.2),
        "oracle_vs_all/traceA600/120/offload@0.2": pc(A6, 120, "offload", "store-all", "oracle", 0.2),
        "oracle_vs_all/coder600/120/lmcache@0.12": pc(C6, 120, "lmcache", "store-all", "oracle", 0.12),
        "oracle_vs_all/coder600/120/offload@0.12": pc(C6, 120, "offload", "store-all", "oracle", 0.12),
        "all_vs_none/traceA1200/40/lmcache@0.35": pc(A12, 40, "lmcache", "store-none", "store-all", 0.35),
        "all_vs_none/traceA1200/40/offload@0.35": pc(A12, 40, "offload", "store-none", "store-all", 0.35),
        "longprompt_vs_all/traceA600/120/lmcache@0.35": pc(A6, 120, "lmcache", "store-all", "long-prompt", 0.35),
        "longprompt_vs_all/traceA600/120/offload@0.35": pc(A6, 120, "offload", "store-all", "long-prompt", 0.35),
        "all_vs_no_tier/traceA600/120/lmcache@0.35": pc(A6, 120, "none", "store-all", "store-all", 0.35, "lmcache"),
        "all_vs_no_tier/traceA600/120/offload@0.35": pc(A6, 120, "none", "store-all", "store-all", 0.35, "offload")}
    out["cells"] = [{"workload": k[0], "host_gb": k[1], "connector": k[2], "policy": k[3], "speed": k[4],
                     "runs": len(v), "p50_ms": [x["p50_ms"] for x in v], "mean_ms": [x["mean_ms"] for x in v],
                     "host_hit_share": [x["host_hit_share"] for x in v]} for k, v in sorted(pool.items())]
    # what the blocking path pays per ms of store time an additive bill charges, on the two equal-hit
    # comparisons: the oracle at 120 GB (per ms it avoids) and store-all over store-none at 40 GB (per ms it adds)
    def multiples(sp, stat):
        if stat == "median":
            o = g("stage2_cpu120", "lmcache", "store-all", sp)["p50_ms"] - g("stage2_cpu120", "lmcache", "oracle", sp)["p50_ms"]
            a = g(S1, "lmcache", "store-all", sp)["p50_ms"] - g(S1, "lmcache", "store-none", sp)["p50_ms"]
        else:
            o = -rb[f"oracle_vs_all/stage2_cpu120/lmcache@{sp}"]["mean_diff_ms"]
            a = robust(f"{S1}/lmcache_store-none_x{sp}", f"{S1}/lmcache_store-all_x{sp}")["mean_diff_ms"]
        return [round(o / saved[f"stage2_cpu120@{sp}"], 2), round(a / g(S1, "lmcache", "store-all", sp)["store_ms_per_request"], 2)]
    out["blocking_multiple_of_store_time"] = {f"{st}@{sp}": multiples(sp, st) for st in ("median", "mean")
                                              for sp in (0.35, 0.2)}
    out["moving_vs_static"] = moving_vs_static(d["runs"])
    out["b_mean_gain_over_store_removed"] = {
        k: round(-rb[f"oracle_vs_all/{k.split('@')[0]}/lmcache@{k.split('@')[1]}"]["mean_diff_ms"] / v, 1)
        for k, v in saved.items()}
    return out


def moving_vs_static(runs: dict) -> dict | None:
    """Campaign4 (notebook BR): per host-tier size, each block's median TTFT under lru (the stock offloading
    connector, store-all), static and prior; within-block percent changes against lru; the registered
    predictions P1-P3 on means of per-run medians."""
    c4 = {k: r for k, r in runs.items() if r.get("campaign") == "campaign4"}
    if not c4:
        return None
    name = lambda r: "lru" if r["connector"] == "offload" else r["policy"]          # noqa: E731
    out = {}
    for cap in sorted({r["host_tier_gb"] for r in c4.values()}):
        blocks = {}
        for r in c4.values():
            if r["host_tier_gb"] == cap:
                t = [x for x in r["ttft_ms"] if x is not None]
                h = r["hits"]
                blocks.setdefault(r["block"], {})[name(r)] = {
                    "p50_ms": pct(t, 0.5), "p99_ms": pct(t, 0.99), "mean_ms": round(sum(t) / len(t), 1),
                    "host_hit_share": round(h["host_hit"] / h["tokens"], 4), "errors": r["errors"],
                    "load": r["load"]}
        pols = ("lru", "static", "prior")
        full = {b: v for b, v in blocks.items()                  # a block counts only with all three runs clean
                if all(p in v and v[p]["load"] and not v[p]["load"]["excluded"] for p in pols)}
        m = {p: sum(v[p]["p50_ms"] for v in full.values()) / len(full) for p in pols} if full else {}
        out[str(cap)] = {
            "blocks": {str(b): v for b, v in sorted(blocks.items())}, "complete_blocks": len(full),
            "mean_p50_ms": {p: round(x, 1) for p, x in m.items()},
            "pct_vs_lru": {p: round(100 * (m[p] / m["lru"] - 1), 1) for p in ("static", "prior")} if m else {},
            "pct_vs_lru_of_mean": {st: {p: round(100 * (sum(v[p][f"{st}_ms"] for v in full.values()) /
                                                     sum(v["lru"][f"{st}_ms"] for v in full.values()) - 1), 1)
                                        for p in ("static", "prior")} for st in ("p99", "mean")} if full else {},
            "within_block_pct_vs_lru": {p: [round(100 * (v[p]["p50_ms"] / v["lru"]["p50_ms"] - 1), 1)
                                            for _b, v in sorted(full.items())] for p in ("static", "prior")},
            "mean_host_hit_share": {p: round(sum(v[p]["host_hit_share"] for v in full.values()) / len(full), 4)
                                    for p in pols} if full else {}}
    reg = {}
    if out.get("40", {}).get("pct_vs_lru"):
        reg["P1_static_faster_than_lru_by_5pct_at_40"] = out["40"]["pct_vs_lru"]["static"] < -5
    if out.get("120", {}).get("pct_vs_lru"):
        reg["P2_static_within_5pct_of_lru_at_120"] = abs(out["120"]["pct_vs_lru"]["static"]) <= 5
        m = out["120"]["mean_p50_ms"]
        reg["P3_prior_slower_than_static_at_120"] = m["prior"] > m["static"]
    return {"per_host_gb": out, "registered": reg}


def main() -> int:
    if "--collect" in sys.argv:
        collect(Path(sys.argv[sys.argv.index("--collect") + 1]))
    d = json.loads(OUT.read_text())
    d["summary"] = summarize(d)
    OUT.write_text(json.dumps(d, separators=(",", ":")) + "\n")
    s = d["summary"]
    for r in s["rows"]:
        print(f"{r['stage']:<14} {r['connector']:<8} {r['policy']:<10} {r['speed']:>5} p50 {r['p50_ms']:>8.1f} "
              f"host hit {r['host_hit_share']}")
    print(json.dumps({k: s[k] for k in ("store_all_minus_store_none", "lmcache_store_ms_saved_per_request",
                                        "checks", "decomposition_stage2", "per_512_token_block",
                                        "sglang_registered", "sglang_write_timing", "replicates")}, indent=1))
    for r in s["sglang_rows"]:
        print(f"sglang {r['host_gb']:>4} {r['policy']:<24} {r['speed']:>5} p50 {r['p50_ms']:>8.1f} "
              f"cached {r['cached_share']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
