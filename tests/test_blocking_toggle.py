"""The campaign-5 collector (notebook §BW): the load-mapping rule and the blocking connector's save time.

The rule was written before the calibration ran, so the collector must compute exactly it: the rate at which
this host's calibration median is as many times its value at 0.05x as the A6000's is at 0.35x, interpolated in
the logarithm of both. The blocking connector's counters are cumulative from the first request; the measured
requests' share is what is left after the last line printed during the warm-up.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_blocking_toggle as bt  # noqa: E402


def test_mapping_interpolates_in_logs_between_the_bracketing_points():
    a6000 = {0.05: 100.0, 0.1: 110.0, 0.2: 200.0, 0.35: 400.0}             # inflation at 0.35x: 4.0
    a100 = {0.05: 50.0, 0.5: 100.0, 1.0: 400.0, 2.0: 5000.0}                # inflation 2 at 0.5, 8 at 1.0
    m = bt.mapping(a6000, a100)
    assert m["target_inflation"] == 4.0
    assert math.isclose(m["rate_at_target"], math.sqrt(0.5), abs_tol=1e-4)  # halfway in log between 0.5 and 1.0
    assert m["k"] == 2.0                                                    # 0.7071 / 0.35 = 2.02 -> two figures


def test_offblock_save_time_drops_the_warmup_share(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "WARM", 2)
    recs = [{"i": i, "warmup": i < 2, "ttft_ms": 10.0 + i, "err": None, "lag_s": 0.0} for i in range(5)]
    log = ["x num_gpu_blocks is: 4562",
           "STOA_SKIPSTORE calls=100 store_jobs=3 stored_gpu_blocks=30 skipped_reqs=0",
           "STOA_HITS reqs=5 measured_reqs=3 measured_tokens=900 measured_gpu_hit=100 measured_host_hit=200",
           "STOA_BLOCKSTORE steps=100 waits=4 store_reqs=4 fwd_ms=50.0 save_ms=8.0 reqs=1",
           "STOA_BLOCKSTORE steps=200 waits=9 store_reqs=9 fwd_ms=90.0 save_ms=20.0 reqs=2",   # still the warm-up
           "STOA_BLOCKSTORE steps=300 waits=15 store_reqs=16 fwd_ms=150.0 save_ms=35.0 reqs=4",
           "STOA_BLOCKSTORE steps=400 waits=21 store_reqs=23 fwd_ms=200.0 save_ms=50.5 reqs=5"]
    stem = tmp_path / "offblock_store-all_x0.84"
    Path(f"{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    Path(f"{stem}.server.log").write_text("\n".join(log) + "\n")
    run = bt.parse(stem)
    assert run["connector"] == "offblock" and run["speed"] == 0.84 and run["gpu_blocks"] == 4562
    assert run["ttft_ms"] == [12.0, 13.0, 14.0]
    assert run["blocking"] == {"waits": 12, "store_reqs": 14, "fwd_ms": 110.0, "save_ms": 30.5,
                               "waits_total": 21, "save_ms_total": 50.5}
    assert run["hits"]["host_hit"] == 200 and run["offload_stored_gpu_blocks"] == 30


def test_load_marks_reads_the_start_line_of_either_launcher():
    a6000 = "1 40 lmcache store-none block1 start 100 12.5 14.0 15.0\n1 end 200 13.5 16.0 16.0\n"
    a100 = "2 40 offload store-none block1 0.35 start 300 7.66 10.22 12.90\n2 end 400 10.02 10.61 12.20\n"
    assert bt.load_marks(a6000) == ({1: (100, 12.5)}, {1: (200, 13.5)})
    assert bt.load_marks(a100) == ({2: (300, 7.66)}, {2: (400, 10.02)})
