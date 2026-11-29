"""vLLM 0.11 offloading connector with a static host tier, for the moving-vs-static replay (notebook BR).

Builds on skipstore_connector (per-request store skip, STOA_SKIPSTORE / STOA_HITS counters), unchanged. With
STOA_HOST_POLICY=static the host tier's manager admits only the blocks a request names in
kv_transfer_params["stoa.store_blocks"] (block indices into the request; plan_static.py computes them), and
never evicts: once the tier is full, further stores are skipped. Without it the stock LRU manager runs.
Load with: kv_connector="StaticStoreOffloadingConnector", kv_connector_module_path="staticstore_connector".
"""
import os

import skipstore_connector as sk
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnectorScheduler
from vllm.v1.kv_offload import cpu as cpu_spec
from vllm.v1.kv_offload.abstract import PrepareStoreOutput
from vllm.v1.kv_offload.backend import Backend
from vllm.v1.kv_offload.lru_manager import LRUOffloadingManager

ADMITTED = set()                                   # block hashes the plan admits to the host tier
STATIC = os.environ.get("STOA_HOST_POLICY") == "static"
_count = {"stored": 0, "skipped_full": 0}


class StaticOffloadingManager(LRUOffloadingManager):
    """Stores only admitted blocks and evicts nothing; a full tier skips the store."""

    def __init__(self, backend: Backend, enable_events: bool = False):
        super().__init__(backend, enable_events)

    def prepare_store(self, block_hashes):
        new = [h for h in block_hashes if h not in self.blocks and h in ADMITTED]
        free = self.backend.get_num_free_blocks()
        _count["skipped_full"] += max(0, len(new) - free)
        new = new[:max(0, free)]
        if not new:
            return PrepareStoreOutput(block_hashes_to_store=[], store_spec=None, block_hashes_evicted=[])
        blocks = self.backend.allocate_blocks(new)
        for h, b in zip(new, blocks):
            self.blocks[h] = b
        _count["stored"] += len(new)
        return PrepareStoreOutput(block_hashes_to_store=new,
                                  store_spec=self.backend.get_load_store_spec(new, blocks),
                                  block_hashes_evicted=[])


if STATIC:
    _get_manager = cpu_spec.CPUOffloadingSpec.get_manager

    def get_manager(self):
        if not getattr(self, "_manager", None):
            lru = _get_manager(self)
            self._manager = StaticOffloadingManager(lru.backend)
        return self._manager

    cpu_spec.CPUOffloadingSpec.get_manager = get_manager

_skip_patched = OffloadingConnectorScheduler._get_reqs_to_store       # skipstore's wrapper of the stock method


def _get_reqs_to_store(self, scheduler_output):
    if STATIC:
        for req_id, _new, _pre in sk.oc.yield_req_data(scheduler_output):
            req = self._requests.get(req_id)
            params = getattr(req, "kv_transfer_params", None) or {}
            for i in params.get("stoa.store_blocks", ()):
                if i < len(req.block_hashes):
                    ADMITTED.add(req.block_hashes[i])
    out = _skip_patched(self, scheduler_output)
    if STATIC and sk._count["calls"] % 100 == 0:
        print(f"STOA_STATIC stored={_count['stored']} skipped_full={_count['skipped_full']} "
              f"admitted_known={len(ADMITTED)}", flush=True)
    return out


OffloadingConnectorScheduler._get_reqs_to_store = _get_reqs_to_store


class StaticStoreOffloadingConnector(sk.SkipStoreOffloadingConnector):
    pass
