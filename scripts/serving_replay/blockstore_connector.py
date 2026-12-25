"""vLLM 0.11 OffloadingConnector in which the step that submits a store waits for it (notebook BW).

The stock `wait_for_save` submits the GPU-to-host copies on the handler's own CUDA stream and returns, so
the copies overlap the following steps. This subclass then synchronizes that stream: the model runner does
not return from the step until every save it submitted has finished. Nothing else changes. Block size, the
host tier and its recency eviction, loads, and the per-request store skip (imported from
skipstore_connector, with its STOA_HITS / STOA_SKIPSTORE instrumentation) are the same code paths as the
asynchronous runs.
Load with: kv_connector="BlockingStoreOffloadingConnector", kv_connector_module_path="blockstore_connector".

STOA_BLOCKSTORE lines (cumulative, every 100 steps) report, over steps that submitted a store:
  fwd_ms   time to synchronize the current stream first, i.e. forward work still queued when the save is
           submitted; the stock connector would pay this later in the step too, so it is not the added delay
  save_ms  time to then synchronize the save stream: the delay this connector adds to the step
"""
import time

import torch

import skipstore_connector  # noqa: F401  (installs the store skip and the hit counters on the stock scheduler)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector

_block = {"steps": 0, "waits": 0, "store_reqs": 0, "fwd_ms": 0.0, "save_ms": 0.0}


class BlockingStoreOffloadingConnector(OffloadingConnector):

    def wait_for_save(self):
        n = len(self._connector_metadata.reqs_to_store)
        super().wait_for_save()
        _block["steps"] += 1
        if n:
            t0 = time.perf_counter()
            torch.cuda.current_stream().synchronize()
            t1 = time.perf_counter()
            for h in self.connector_worker.worker.handlers:
                stream = getattr(h, "d2h_stream", None)
                if stream is not None:
                    stream.synchronize()
            t2 = time.perf_counter()
            _block["waits"] += 1
            _block["store_reqs"] += n
            _block["fwd_ms"] += 1e3 * (t1 - t0)
            _block["save_ms"] += 1e3 * (t2 - t1)
        if _block["steps"] % 100 == 0:
            print(f"STOA_BLOCKSTORE steps={_block['steps']} waits={_block['waits']} store_reqs={_block['store_reqs']} "
                  f"fwd_ms={_block['fwd_ms']:.1f} save_ms={_block['save_ms']:.1f}", flush=True)
