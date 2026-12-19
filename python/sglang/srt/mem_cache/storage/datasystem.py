import hashlib
import json

import torch
from hisparse_onload import open_store
from sglang.srt.mem_cache.hicache_storage import (
    HiCachePageStorage,
    PoolName,
    l3_page_span,
    restorable_pool_prefixes,
)


class DataSystemStorage(HiCachePageStorage):
    """Rank-local, full-page HiCache storage using host KV object leases."""

    requires_rank_local_backup = True

    def __init__(self, storage_config, kwargs=None):
        cfg = storage_config
        extra = cfg.extra_config or {}
        compatibility_id = extra.get("compatibility_id")
        if not isinstance(compatibility_id, str) or not compatibility_id:
            raise ValueError(
                "DataSystem HiCache requires a model/layout compatibility_id"
            )
        if (
            cfg.should_split_heads
            or cfg.unified_suffixes is not None
            or cfg.unified_pool_plans is not None
            or cfg.kv_sharded_store
        ):
            raise ValueError(
                "DataSystem HiCache supports rank-local whole-page storage"
            )
        self.store = open_store(
            extra["datasystem"], require_prefix_candidate=True, host_only=True
        )
        self.domain = (
            "sglang-hicache-v1",
            compatibility_id,
            cfg.model_name,
            cfg.tp_rank,
            cfg.tp_size,
            cfg.pp_rank,
            cfg.pp_size,
            cfg.attn_cp_rank,
            cfg.attn_cp_size,
            cfg.dcp_rank,
            cfg.dcp_size,
            cfg.dp_rank,
        )

    def _address(self, key):
        return hashlib.sha256(
            json.dumps((self.domain, key), separators=(",", ":")).encode()
        ).hexdigest()

    def _lookup(self, keys):
        return self.store.resolve([self._address(key) for key in keys]) if keys else []

    def batch_exists(self, keys, extra_info=None):
        manifests = self._lookup(keys)
        return next(
            (i for i, m in enumerate(manifests) if not m or "data" not in m),
            len(manifests),
        )

    def exists(self, key):
        return self.batch_exists([key]) == 1

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        names = list(
            dict.fromkeys([PoolName.KV] + [t.name for t in (pool_transfers or [])])
        )
        present = {
            name: [
                bool(m and "data" in m)
                for m in self._lookup([self._log_key(name, k) for k in keys])
            ]
            for name in names
        }
        return restorable_pool_prefixes(
            keys, pool_transfers, lambda i, name: present[name][i]
        )

    def get(self, key, target_location=None, target_sizes=None):
        (manifest,) = self._lookup([key])
        return self._read(manifest, target_location)

    def _read(self, manifest, target_location):
        if not manifest or "data" not in manifest:
            return None
        try:
            lease = self.store.acquire_read(manifest["data"])
        except KeyError:
            return None
        with lease:
            view = lease.view.cast("B")
            if target_location is None:
                target_location = torch.empty(view.nbytes, dtype=torch.uint8)
            if target_location.numel() * target_location.element_size() != view.nbytes:
                return None
            if (
                target_location.device.type != "cpu"
                or not target_location.is_contiguous()
            ):
                raise ValueError("DataSystem HiCache expects a contiguous host target")
            memoryview(target_location.view(torch.uint8).numpy()).cast("B")[:] = view
        return target_location

    def set(self, key, value=None, target_location=None, target_sizes=None):
        if value.device.type != "cpu":
            raise ValueError("DataSystem HiCache expects a host source")
        addr = self._address(key)
        view = memoryview(value.contiguous().view(torch.uint8).numpy()).cast("B")
        with self.store.prefix_candidate(addr, roles=("data",)) as candidate:
            ref = self.store.put(candidate.shard_id("data"), view)
            candidate.publish({"data": ref}, required_roles=("data",))
            return candidate.matches

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        targets = (
            target_locations if target_locations is not None else [None] * len(keys)
        )
        return [
            self._read(manifest, target)
            for manifest, target in zip(self._lookup(keys), targets, strict=True)
        ]

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        return all(
            self.set(key, value) for key, value in zip(keys, values, strict=True)
        )

    def _batch_v1(self, keys, indices, op):
        pool = self.mem_pool_host
        span = l3_page_span(pool)
        if len(indices) != len(keys) * span:
            return [False] * len(keys)
        return [
            op(PoolName.KV, key, pool, row)
            for key, row in zip(keys, indices[::span].tolist())
        ]

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        return self._batch_v1(keys, host_indices, self._read_page)

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        return self._batch_v1(keys, host_indices, self._write_page)
