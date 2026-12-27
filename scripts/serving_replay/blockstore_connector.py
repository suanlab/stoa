"""vLLM 0.11 OffloadingConnector with a serial, blocking save (notebook BW).

The stock `wait_for_save` submits the GPU-to-host copies on the handler's own CUDA stream and returns. It is
called while the step's forward kernels are still queued, so the copies run beside the forward pass and
beside later steps. This subclass makes the save serial: it first waits for the forward work of the step,
then submits the copies, then waits for them, so the model runner does not return from the step until
every save has finished and no save overlaps computation. Nothing else changes. Block size, the host tier
and its recency eviction, loads, and the per-request store skip (imported from skipstore_connector, with
its STOA_HITS / STOA_SKIPSTORE instrumentation) are the same code paths as the asynchronous runs.
Load with: kv_connector="BlockingStoreOffloadingConnector", kv_connector_module_path="blockstore_connector".

A first version submitted the copies before waiting for the forward work and then synchronized both
streams. In a 300-request smoke run its steps waited 86.1 s for the forward work and 8.6 ms in total for
the saves: the copies had finished inside the forward pass, so nothing was added. That version ran in no
campaign.

STOA_BLOCKSTORE lines (cumulative, every 100 steps) report, over steps that submitted a store:
  fwd_ms   time to synchronize the current stream, i.e. the forward work of the step; a step pays it in
           the stock connector too (before sampling), so it is not added delay
  save_ms  time from submitting the copies to the end of the save-stream synchronize: the added delay
  reqs     requests the scheduler has looked up so far (scheduler and model runner share one process here)
"""
import time

import torch

import skipstore_connector  # noqa: F401  (installs the store skip and the hit counters on the stock scheduler)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector

_block = {"steps": 0, "waits": 0, "store_reqs": 0, "fwd_ms": 0.0, "save_ms": 0.0}


class BlockingStoreOffloadingConnector(OffloadingConnector):

    def wait_for_save(self):
        n = len(self._connector_metadata.reqs_to_store)
        _block["steps"] += 1
        if not n:
            super().wait_for_save()
        else:
            t0 = time.perf_counter()
            torch.cuda.current_stream().synchronize()
            t1 = time.perf_counter()
            super().wait_for_save()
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
            # reqs: requests the scheduler has looked up so far, so a reader can drop the warm-up's share
            print(f"STOA_BLOCKSTORE steps={_block['steps']} waits={_block['waits']} store_reqs={_block['store_reqs']} "
                  f"fwd_ms={_block['fwd_ms']:.1f} save_ms={_block['save_ms']:.1f} "
                  f"reqs={len(skipstore_connector._hits)}", flush=True)
