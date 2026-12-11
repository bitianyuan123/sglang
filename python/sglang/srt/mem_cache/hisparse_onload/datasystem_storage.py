# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project
"""HiCache storage backend on DataSystem, for a bounded host pool in front of a larger KV pool.

Load it without registering a built-in name::

    --hicache-storage-backend dynamic
    --hicache-storage-backend-extra-config '{"backend_name": "datasystem",
        "module_path": "sglang.srt.mem_cache.hisparse_onload.datasystem_storage",
        "class_name": "DataSystemHiCacheStorage"}'

Extra keys: ``datasystem_budget_mib`` bounds the local DataSystem window (default 1024);
``datasystem_step_budget_mib`` bounds the bytes fetched for one lookup or read batch (default 64);
``datasystem_library`` names the native library when it is not the installed one;
``datasystem_fetch`` is the qualified name of a callable that completes pending remote transfers;
``datasystem_worker`` is ``host:port`` of a worker that holds the finished pages of every host. With it
the local window keeps only the working set: a page is written to the worker before it is published
here, and a page that is not in the window is read from the worker when it is next needed.

A page is one object published under its storage key. The generic page functions read and write whole
pages through the host pool's flat page views, so every host layout SGLang already supports stays valid.
"""
from __future__ import annotations

import importlib
import logging
import threading
from typing import Any, List, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    l3_page_span,
)
from sglang.srt.mem_cache.hisparse_onload.page_store import PageStore

from yr.datasystem.hisparse_onload.page_directory import PageDirectory

logger = logging.getLogger(__name__)


def _load_callable(qualname: str):
    module_path, _, name = qualname.rpartition(".")
    return getattr(importlib.import_module(module_path), name)


def _worker_source(backend, address: str):
    from yr.datasystem.hisparse_onload.datasystem_source import DataSystemSource

    host, port = address.rsplit(":", 1)
    return DataSystemSource.connect(backend, host, int(port))


def _bytes(tensor: torch.Tensor):
    return tensor.contiguous().view(torch.uint8).reshape(-1).numpy()


class DataSystemHiCacheStorage(HiCacheStorage):
    def __init__(self, storage_config: HiCacheStorageConfig, kwargs: Optional[dict] = None):
        from yr.datasystem.hisparse_onload.native_backend import NativeBackend

        extra = storage_config.extra_config or {}
        fetch_name = extra.get("datasystem_fetch")
        worker = extra.get("datasystem_worker")
        backend = NativeBackend(library=extra.get("datasystem_library"),
                                budget_bytes=int(extra.get("datasystem_budget_mib", 1024)) << 20,
                                external_backing=worker is not None)
        source = None if worker is None else _worker_source(backend, worker)
        self.store = PageStore(
            backend,
            compatibility_id=storage_config.model_name or "sglang",
            byte_budget=int(extra.get("datasystem_step_budget_mib", 64)) << 20,
            fetch=None if fetch_name is None else _load_callable(fetch_name),
            source=source,
        )
        self._io_lock = threading.Lock()
        # Which object each host page last read or wrote: the map a row-level swap-in starts from.
        self.directory = PageDirectory()
        logger.info("DataSystemHiCacheStorage: local window %s MiB", extra.get("datasystem_budget_mib", 1024))

    @staticmethod
    def _scoped(name: PoolName, key: str) -> str:
        return key if name == PoolName.KV else f"{key}.{name}"

    # ---- single-key surface ----

    def get(self, key: str, target_location: Optional[Any] = None,
            target_sizes: Optional[Any] = None) -> Optional[torch.Tensor]:
        if target_location is None:
            return None
        with self._io_lock:
            return target_location if self.store.read(key, _bytes(target_location)) else None

    def set(self, key: str, value: Optional[Any] = None, target_location: Optional[Any] = None,
            target_sizes: Optional[Any] = None) -> bool:
        source = value if value is not None else target_location
        if source is None:
            return False
        with self._io_lock:
            return self.store.write(key, _bytes(source))

    def exists(self, key: str) -> bool:
        return self.store.exists(key)

    def batch_get(self, keys: List[str], target_locations: Optional[Any] = None,
                  target_sizes: Optional[Any] = None) -> List[Optional[torch.Tensor]]:
        locations = target_locations or [None] * len(keys)
        return [self.get(key, location) for key, location in zip(keys, locations)]

    def batch_set(self, keys: List[str], values: Optional[Any] = None, target_locations: Optional[Any] = None,
                  target_sizes: Optional[Any] = None) -> bool:
        sources = values if values is not None else target_locations or []
        results = [self.set(key, source) for key, source in zip(keys, sources)]
        return len(results) == len(keys) and all(results)

    def batch_exists(self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None) -> int:
        return self.store.prefix_length(keys)

    # ---- host-index surface ----

    def batch_get_v1(self, keys: List[str], host_indices: torch.Tensor,
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> List[bool]:
        host_pool = self.mem_pool_host
        span = l3_page_span(host_pool)
        return [self._read_page(PoolName.KV, key, host_pool, int(host_indices[i * span]))
                for i, key in enumerate(keys)]

    def batch_set_v1(self, keys: List[str], host_indices: torch.Tensor,
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> List[bool]:
        host_pool = self.mem_pool_host
        span = l3_page_span(host_pool)
        return [self._write_page(PoolName.KV, key, host_pool, int(host_indices[i * span]))
                for i, key in enumerate(keys)]

    # ---- multi-pool surface ----

    def batch_exists_v2(self, keys: List[str], pool_transfers: Optional[List[PoolTransfer]] = None,
                        extra_info: Optional[HiCacheStorageExtraInfo] = None) -> PoolTransferResult:
        with self._io_lock:
            kv_pages = self.store.prefix_length(keys)
            final_pages = kv_pages
            hit_counts = {PoolName.KV: kv_pages} if kv_pages else {}
            for transfer in pool_transfers or []:
                if final_pages == 0:
                    break
                boundary = self._pool_boundary(transfer, keys, kv_pages)
                if boundary:
                    hit_counts[transfer.name] = boundary
                final_pages = min(final_pages, boundary)
        return PoolTransferResult(final_pages, hit_counts)

    def _pool_boundary(self, transfer: PoolTransfer, keys: List[str], kv_pages: int) -> int:
        scoped = [self._scoped(transfer.name, key) for key in keys]
        if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
            return min(kv_pages, self.store.prefix_length(scoped))
        trailing = max(1, len(transfer.keys) if transfer.keys else 1)
        for prefix_len in range(kv_pages, 0, -1):
            if self.store.prefix_length(scoped[max(0, prefix_len - trailing):prefix_len]) == min(trailing, prefix_len):
                return prefix_len
        return 0

    def batch_get_v2(self, transfers: List[PoolTransfer],
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> dict[str, List[bool]]:
        return self._batch_io(transfers, self._read_page)

    def batch_set_v2(self, transfers: List[PoolTransfer],
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> dict[str, List[bool]]:
        return self._batch_io(transfers, self._write_page)

    def _batch_io(self, transfers: List[PoolTransfer], op) -> dict[str, List[bool]]:
        results: dict[str, List[bool]] = {}
        for transfer in transfers:
            host_pool = self.registered_pools[transfer.name]
            keys = transfer.keys or []
            span = l3_page_span(host_pool)
            host_indices = transfer.host_indices
            if host_indices is None or host_indices.numel() != len(keys) * span:
                logger.error("DataSystem storage indices length mismatch for %s", transfer.name)
                results[transfer.name] = [False] * len(keys)
                continue
            results[transfer.name] = [op(transfer.name, key, host_pool, int(host_indices[i * span]))
                                      for i, key in enumerate(keys)]
        return results

    def _read_page(self, name: PoolName, key: str, host_pool, page_offset: int) -> bool:
        page = host_pool.get_dummy_flat_data_page()
        with self._io_lock:
            fetched = self.store.read(self._scoped(name, key), _bytes(page))
        if fetched:
            host_pool.set_from_flat_data_page(page_offset, page)
            self._remember(name, key, host_pool, page_offset)
        return fetched

    def _write_page(self, name: PoolName, key: str, host_pool, page_offset: int) -> bool:
        page = host_pool.get_data_page(page_offset, flat=True)
        with self._io_lock:
            written = self.store.write(self._scoped(name, key), _bytes(page))
        if written:
            self._remember(name, key, host_pool, page_offset)
        return written

    def _remember(self, name: PoolName, key: str, host_pool, page_offset: int) -> None:
        """Records which published object a host page holds, and at which version."""
        object_key = self._scoped(name, key)
        version = self.store.version(object_key)
        if version >= 0:
            self.directory.bind(page_offset // l3_page_span(host_pool), object_key, version)
