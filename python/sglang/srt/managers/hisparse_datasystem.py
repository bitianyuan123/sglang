"""DataSystem backing pages for single-step CUDA DSA and private DeepSeek V4 C4."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
from collections import defaultdict
from contextlib import ExitStack
from functools import cached_property, wraps

import torch
from hisparse_onload import (
    DrainError,
    PageTransfer,
    RowLayout,
    open_store,
    write_blocks,
)
from hisparse_onload.prefix_snapshot import PrefixLookup
from sglang.srt.managers.hisparse_coordinator import (
    HiSparseAct,
    HiSparseCoordinator,
    device_module,
)
from sglang.srt.managers.hisparse_datasystem_handoff import DataSystemPDHandoff
from sglang.srt.managers.hisparse_page_source import (
    DataSystemPageSource,
    RequestPages,
    export_miss_plan,
)
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.runtime_context import get_disagg, get_parallel

logger = logging.getLogger(__name__)


def requires_healthy_device(method):
    @wraps(method)
    def checked(self, *args, **kwargs):
        if self._device_failure is not None:
            raise RuntimeError(
                "DataSystem HiSparse device failed to drain; restart this worker"
            ) from self._device_failure
        try:
            return method(self, *args, **kwargs)
        except DrainError as exc:
            self._device_failure = exc
            raise

    return checked


class DataSystemCoordinator(HiSparseCoordinator):
    plan_only = True
    c4_storage = None
    _c4_slots = False
    handoff = None
    mapped_reader = None
    indexer_queue = None
    _use_indexer_queue = False

    @staticmethod
    def mapped_budget(params, *, graph=False):
        budget = params.get("mapped_history_bytes", 0)
        if type(budget) is not int or budget < 0:
            raise ValueError("mapped_history_bytes must be a nonnegative byte budget")
        if not budget:
            if graph:
                raise ValueError(
                    "DataSystem HiSparse requires --disable-cuda-graph or local mapped_history_bytes"
                )
            return 0
        local = params.get("local", {})
        if (
            params.get("backend", "datasystem") != "datasystem"
            or not local.get("host")
            or not local.get("port")
            or local.get("service_discovery") is not None
            or params.get("owner", local) != local
            or params.get("rh2d_mode", "staged") != "staged"
            or params.get("native_read_mode", "off") != "off"
            or any(
                key in params
                for key in (
                    "rh2d_provider",
                    "read_transport",
                    "row_cache",
                    "host_cache",
                    "pd_handoff_secret_env",
                )
            )
            or os.getenv("HISPARSE_INDEXER_QUEUE", "0") != "0"
        ):
            raise ValueError(
                "mapped history needs local DataSystem and a dedicated reader"
            )
        return budget

    @staticmethod
    def _c4_storage(allocator, params, budget):
        from hisparse_onload import C4Storage, Segment

        if not isinstance(allocator, DeepSeekV4HiSparseTokenToKVPoolAllocator):
            raise TypeError("c4_storage requires a DeepSeek V4 HiSparse allocator")
        if (
            get_disagg().disaggregation_mode != "null"
            or budget
            or params.get("compatibility_id") is not None
            or any(k.startswith("pd_handoff_") for k in params)
        ):
            raise ValueError(
                "DataSystem C4 supports private requests only, without P/D, "
                "shared prefixes or mapped history"
            )
        pool = allocator.get_hisparse_kvcache()
        if (
            pool.compress_ratio != 4
            or pool.bytes_per_page_padded != 37440
            or pool.kv_cache_total_dim != 584
            or pool.store_dtype != torch.uint8
            or not pool.kv_buffer
            or any(
                t.dtype != torch.uint8
                or t.ndim != 2
                or not t.shape[0]
                or t.shape[1] != pool.bytes_per_page_padded
                for t in pool.kv_buffer
            )
        ):
            raise ValueError("invalid DeepSeek V4 C4 page buffer")
        layout = RowLayout(
            pool.page_size,
            pool.bytes_per_page_padded,
            (Segment(0, 576, 576), Segment(pool.page_size * 576, 8, 8)),
        )
        return C4Storage.create(layout, params.pop("c4_storage"))

    def __init__(self, *, datasystem, **kwargs):
        params = dict(datasystem)
        budget = self.mapped_budget(params)
        params.pop("mapped_history_bytes", None)
        queue = os.getenv("HISPARSE_INDEXER_QUEUE", "0")
        if queue not in ("0", "1"):
            raise ValueError("expected HISPARSE_INDEXER_QUEUE=0 or 1")
        allocator = kwargs["token_to_kv_pool_allocator"]
        if "c4_storage" in params:
            self.c4_storage = self._c4_storage(allocator, params, budget)
            for flag in ("HISPARSE_SGLANG_C4_SLOTS", "HISPARSE_SGLANG_C4_TAIL"):
                if os.getenv(flag, "0") not in ("0", "1"):
                    raise ValueError(f"{flag} must be 0 or 1")
            self._c4_slots = os.getenv("HISPARSE_SGLANG_C4_SLOTS", "0") == "1"
            pool = allocator.get_hisparse_kvcache()
        else:
            pool = allocator.get_kvcache()
            if isinstance(allocator, DeepSeekV4HiSparseTokenToKVPoolAllocator):
                raise ValueError(
                    "DeepSeek V4 requires c4_storage=native or interleaved"
                )
        if (
            torch.version.hip
            or torch.device(kwargs["device"]).type != "cuda"
            or (
                self.c4_storage is None
                and (
                    not isinstance(pool, HiSparseDSATokenToKVPool)
                    or pool.index_kpool != 1
                )
            )
            or kwargs["num_draft_tokens"]
        ):
            raise ValueError(
                "DataSystem HiSparse requires single-step CUDA DSA with unpooled index keys or C4"
            )
        if any(t.numel() and not t.is_contiguous() for t in pool.kv_buffer):
            raise ValueError("DataSystem HiSparse requires contiguous MLA rows")
        self.compatibility_id = params.pop("compatibility_id", None)
        secret_env = params.pop("pd_handoff_secret_env", None)
        timeout = params.pop("pd_handoff_timeout", 120)
        handoff_mode = params.pop("pd_handoff_mode", "copy")
        if (
            params.get("native_read_prebind", "lazy") != "lazy"
            and handoff_mode != "adopt"
        ):
            raise ValueError("native_read_prebind requires pd_handoff_mode=adopt")
        if (
            params.get("extent_pages", 1) != 1
            and handoff_mode != "adopt"
            and self.c4_storage is None
        ):
            raise ValueError("extent_pages requires pd_handoff_mode=adopt")
        if handoff_mode != "copy" and secret_env is None:
            raise ValueError("pd_handoff_mode requires pd_handoff_secret_env")
        if "pd_handoff_secret" in params:
            raise ValueError("configure pd_handoff_secret_env to read the handoff key")
        if secret_env is not None:
            if (
                not isinstance(secret_env, str)
                or not secret_env.isascii()
                or not secret_env.isidentifier()
            ):
                raise ValueError(
                    "pd_handoff_secret_env requires an environment variable name"
                )
            secret = os.environ.get(secret_env)
            if not secret:
                raise ValueError(f"missing DataSystem handoff key in {secret_env}")
            if not self.compatibility_id or get_parallel().attn_cp_size != 1:
                raise ValueError(
                    "DataSystem P/D handoff requires compatibility_id and single-rank DSA"
                )
            self.handoff = DataSystemPDHandoff(
                self, secret, timeout, namespace=params["namespace"], mode=handoff_mode
            )
        if self.compatibility_id is not None and (
            not isinstance(self.compatibility_id, str) or not self.compatibility_id
        ):
            raise ValueError(
                "compatibility_id must identify an immutable model and attention configuration"
            )
        if self.compatibility_id and (
            get_parallel().tp_size != 1 or get_parallel().pp_size != 1
        ):
            raise ValueError("DataSystem prefix publication currently requires TP=PP=1")
        ingress = params.pop("ingress_tokens", pool.page_size)
        if type(ingress) is not int or ingress <= 0 or ingress % pool.page_size:
            raise ValueError("ingress_tokens must be positive and page-aligned")
        self.ingress_token_limit = ingress
        self.store = open_store(
            params, require_prefix_candidate=bool(self.compatibility_id)
        )
        if handoff_mode == "adopt" and not all(
            callable(getattr(self.store, name, None))
            for name in (
                "publish_request",
                "claim_request",
                "request_status",
                "cancel_request",
                "finish_request",
            )
        ):
            raise ValueError("DataSystem SDK lacks request handoff support")
        super().__init__(**kwargs, ingress_tokens=ingress)
        self.transfer = PageTransfer(self.store)
        self.kv_layers = {i: t for i, t in enumerate(pool.kv_buffer) if t.numel()}
        if self.c4_storage is not None:
            self.row_layout = self.c4_storage.device
            self.index_layers = {}
            page_bytes = self.c4_storage.storage.page_bytes
        else:
            self.row_layout = RowLayout.linear(self.page_size, self.item_size_bytes)
            self.index_layers = {
                i: t for i, t in enumerate(pool.index_key_cache.buffer) if t.numel()
            }
            if any(
                t.stride(0) * t.element_size() != self.item_size_bytes
                for t in self.kv_layers.values()
            ):
                raise ValueError("host and device MLA row sizes differ")
            page_bytes = self.row_layout.page_bytes
        largest_page = max(
            [page_bytes]
            + [
                t.stride(0) * t.element_size()
                for t in self.index_layers.values()
                if self.compatibility_id
            ]
        )
        if self.store.window_bytes < largest_page + budget:
            raise ValueError(
                f"DataSystem window must hold one page ({largest_page} bytes)"
                f" plus mapped history ({budget} bytes)"
            )
        self.shards = {f"kv{i}" for i in self.kv_layers} | {
            f"index{i}" for i in self.index_layers
        }
        self.requests = {}
        self._pd_prefixes = {}
        self._undrained_holds = []
        self._ready_shared_layers = ()
        self._device_failure = None
        self._plan_columns = torch.arange(self.top_k, device=self.device)
        if not self.enable_prefetch:
            shape = (self.req_to_host_pool.shape[0], self.top_k)
            self._miss_src = torch.empty(shape, dtype=torch.int64, device=self.device)
            self._miss_dst = torch.empty(shape, dtype=torch.int32, device=self.device)
            self._miss_count = torch.empty(
                shape[0], dtype=torch.int32, device=self.device
            )

        self._use_indexer_queue = queue == "1"
        if budget:
            from sglang.srt.managers.hisparse_mapped import MappedDSAReader

            self.mapped_reader = MappedDSAReader(self, budget)

    def _prefix_keys(self, req, limit):
        if (
            not self.compatibility_id
            or req.multimodal_inputs is not None
            or req.input_embeds is not None
            or req.positional_embed_overrides is not None
            or req.lora_id is not None
            or req.bidir_prefix_len >= 0
            or req.session is not None
            or req.is_dllm()
            or req.skip_radix_cache_insert
        ):
            return []
        domain = (
            "sglang-dsa-v1",
            self.compatibility_id,
            req.cache_salt,
            req.extra_key,
            str(self.mem_pool_device.store_dtype),
            self.page_size,
            self.item_size_bytes,
            sorted((i, t.shape[1], str(t.dtype)) for i, t in self.index_layers.items()),
            sorted(self.kv_layers),
        )
        digest = hashlib.sha256(
            json.dumps(domain, separators=(",", ":")).encode()
        ).digest()
        ids = req.origin_input_ids
        keys = []
        for end in range(self.page_size, min(limit, len(ids)) + 1, self.page_size):
            page = ids[end - self.page_size : end]
            digest = hashlib.sha256(
                digest + struct.pack(f"<{self.page_size}q", *page)
            ).digest()
            keys.append(digest.hex())
        return keys

    def _index_page(self, logical_rows):
        if isinstance(logical_rows, torch.Tensor):
            logical_rows = logical_rows.tolist()
        first = logical_rows[0]
        if first % self.page_size or logical_rows != list(
            range(first, first + self.page_size)
        ):
            raise ValueError("DSA indexer expects a contiguous, aligned logical page")
        return first // self.page_size

    def _index_parts(self, logical_rows):
        page = self._index_page(logical_rows)
        for layer, tensor in self.index_layers.items():
            size = tensor.stride(0) * tensor.element_size()
            yield f"index{layer}", tensor, RowLayout.linear(1, size), page, size

    def _index_reads(self, shards, logical_rows):
        for name, tensor, layout, source, _ in self._index_parts(logical_rows):
            yield shards[name], tensor, layout, layout, [(0, source)]

    def _bind_prefix(self, state, logical_rows):
        if not state.holds:
            return
        self.transfer.gather_batch(
            self._prefix_reads(state.holds, logical_rows), request_id=state.request_id
        )
        for page, hold in enumerate(state.holds):
            for layer in self.kv_layers:
                state.pages[layer, page] = self.transfer, hold[f"kv{layer}"]

    def _prefix_reads(self, complete, logical, physical=None):
        for i, shards in enumerate(complete):
            span = slice(i * self.page_size, (i + 1) * self.page_size)
            yield from self._index_reads(shards, logical[span])
            if physical is None:
                continue
            pairs = list(enumerate(physical[span]))
            for layer, tensor in self.kv_layers.items():
                yield (
                    shards[f"kv{layer}"],
                    tensor,
                    self.row_layout,
                    self.row_layout,
                    pairs,
                )

    def _page_parts(self, tensors, pairs, logical_rows):
        size = self.page_size * self.item_size_bytes
        for layer in self.kv_layers:
            yield f"kv{layer}", tensors[layer], self.row_layout, pairs, size
        for role, tensor, layout, source, size in self._index_parts(logical_rows):
            yield role, tensor, layout, [(source, 0)], size

    def _page_matches(self, shards, parts):
        if shards.keys() != self.shards:
            return False
        for role, tensor, layout, rows, size in parts:
            ref = shards[role]
            if ref.size != size or not ref.digest:
                return False
            payload = bytearray(size)
            write_blocks(
                tensor, payload, layout, layout, rows, mapped=self.transfer.mapped
            ).wait()
            if hashlib.sha256(payload).hexdigest() != ref.digest:
                return False
        return True

    def _publish_page(self, key, existing, parts):
        if existing is not None:
            return existing if self._page_matches(existing, parts) else None
        with self.store.prefix_candidate(key, roles=self.shards) as candidate:
            shards = {
                role: self.transfer.write(
                    candidate.shard_id(role), tensor, layout, layout, rows, size
                )
                for role, tensor, layout, rows, size in parts
            }
            winner = candidate.publish(shards, required_roles=self.shards)
            return winner if candidate.matches else None

    def _history_matches(self, req, keys):
        length = len(keys) * self.page_size
        manifests = self.store.resolve(keys)
        if any(not page or page.keys() != self.shards for page in manifests):
            return False
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        logical = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :length
        ].long()
        physical = self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
            logical
        ).tolist()
        logical = logical.tolist()
        for i, shards in enumerate(manifests):
            span = slice(i * self.page_size, (i + 1) * self.page_size)
            pairs = list(zip(physical[span], range(self.page_size)))
            parts = self._page_parts(self.kv_layers, pairs, logical[span])
            if not self._page_matches(shards, parts):
                return False
        return True

    def _retain_prefix(self, keys, holds):
        complete = []
        lookup = PrefixLookup(self.store, keys)
        manifests = lookup.manifests()
        for key in keys:
            shards = manifests[key]
            if not shards or set(shards) != self.shards:
                break
            try:
                retained = lookup.retain(key)
            except KeyError:
                break
            holds.callback(retained.release)
            complete.append(retained)
        return complete

    def pd_prefix_tokens(self, req):
        if self.handoff and self.handoff.key(req) in self.handoff.receivers:
            return self.handoff.receivers[self.handoff.key(req)][2]
        return len(self._pd_prefixes.get(req.rid, ())) * self.page_size

    def cancel_pd_receive(self, req):
        if self.handoff:
            self.handoff.cancel_receiver(self.handoff.key(req))
        holds = self._pd_prefixes.get(req.rid)
        if holds is not None:
            while holds:
                holds[-1].release()
                holds.pop()
            del self._pd_prefixes[req.rid]

    @requires_healthy_device
    def prepare_pd_receive(self, req, length, *, allow_prefix):
        if self.c4_storage is not None:
            raise ValueError("private DataSystem C4 rows cannot be used for P/D")
        if self.handoff and allow_prefix and 0 < length == len(req.origin_input_ids):
            return self.handoff.prepare(req, length)
        if req.rid in self._pd_prefixes:
            raise RuntimeError("PD destination was already prepared")
        with ExitStack() as holds:
            keys = self._prefix_keys(req, length - 1) if allow_prefix else []
            prefix = self._retain_prefix(keys, holds) if keys else []
            suffix = length - len(prefix) * self.page_size
            needed = (suffix + self.page_size - 1) // self.page_size * self.page_size
            if prefix and needed <= self.mem_pool_host.available_size():
                self._pd_prefixes[req.rid] = prefix
                holds.pop_all()
            return needed

    def _restore_one(self, req):
        old = req.prefix_len
        if old % self.page_size or (old and not req.kv.holds_kv):
            return None
        limit = min(
            req.extend_end - 1, req._compute_max_prefix_len(len(req.origin_input_ids))
        )
        keys = self._prefix_keys(req, limit)
        previous = old // self.page_size
        available = self.token_to_kv_pool_allocator.available_size() // self.page_size
        suffix = keys[previous : previous + available]
        if not suffix:
            return None
        with ExitStack() as holds:
            complete = self._retain_prefix(suffix, holds)
            if complete and (
                not previous or self._history_matches(req, keys[:previous])
            ):
                try:
                    return self._restore_pages(complete, req.rid)
                except DrainError:
                    self._undrained_holds.append(holds.pop_all())
                    raise
        return None

    def _restore_pages(self, complete, request_id):
        length = len(complete) * self.page_size
        zero = torch.tensor([0], dtype=torch.int64)
        size = torch.tensor([length], dtype=torch.int64)
        locations = self.token_to_kv_pool_allocator.alloc_extend(
            zero.to(self.device),
            zero,
            size.to(self.device),
            size,
            torch.full((1,), -1, device=self.device, dtype=torch.int64),
            length,
        )
        if locations is None:
            return None
        try:
            physical = self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
                locations
            ).tolist()
            logical = locations.tolist()
            self.transfer.gather_batch(
                self._prefix_reads(complete, logical, physical), request_id=request_id
            )
        except DrainError:
            raise
        except KeyError:
            self.token_to_kv_pool_allocator.free(locations)
            return None
        except Exception:
            self.token_to_kv_pool_allocator.free(locations)
            raise
        return locations

    @requires_healthy_device
    def restore_prefill_prefixes(self, batch):
        restored = {}
        if self.compatibility_id:
            try:
                for req in batch.reqs:
                    locations = self._restore_one(req)
                    if locations is not None:
                        restored[req.rid] = locations
            except DrainError:
                raise
            except Exception:
                for locations in restored.values():
                    self.token_to_kv_pool_allocator.free(locations)
                raise
            for req in batch.reqs:
                if req.rid in restored:
                    locs = restored[req.rid]
                    end = req.prefix_len + len(locs)
                    if req.kv.holds_kv:
                        self.req_to_token_pool.req_to_token[
                            req.kv.req_pool_idx, req.prefix_len : end
                        ] = locs
                    req.prefix_len = req.num_matched_prefix_tokens = end
                    req.storage_hit_length += len(locs)
        return restored

    @cached_property
    def _page_source(self):
        return DataSystemPageSource(
            self.transfer, self.row_layout, self.kv_layers, c4=self.c4_storage
        )

    @property
    def _write_pipeline(self):
        return self._page_source._write_pipeline

    def _write_rows(self, state, start, rows, tensors, *, keys=(), logical_rows=(), decode=False):
        publish = None
        if keys:
            def publish(key, existing, pairs, offset, count):
                parts = self._page_parts(tensors, pairs, logical_rows[offset : offset + count])
                return self._publish_page(key, existing, parts)

        return self._page_source.append(
            state, start, rows, tensors, keys=keys, publish=publish, decode=decode
        )

    def _new_state(self, request_id):
        return self._page_source.new_request(request_id)

    def _apply_plan(self, plan, layer):
        self._page_source.gather(self.requests, plan, layer)

    def _admit(self, req, rows, tensors, logical_rows):
        slot = req.kv.req_pool_idx
        if slot in self.requests:
            raise RuntimeError("HiSparse request slot is still occupied")
        state = self._new_state(req.rid)
        state.holds = self._pd_prefixes.pop(req.rid, [])
        state.pd_prefix_len = state.length = len(state.holds) * self.page_size
        try:
            keys = self._prefix_keys(req, len(logical_rows))
            self._bind_prefix(state, logical_rows)
            self._write_rows(
                state,
                state.length,
                rows,
                tensors,
                keys=keys,
                logical_rows=logical_rows[state.length :],
            )
            if self.mapped_reader is not None:
                self.mapped_reader.admit(slot, state, rows, tensors)
            self._page_source.prepare_indexes(state)
        except DrainError:
            self._undrained_holds.append(state)
            raise
        except Exception:
            state.close()
            raise
        self.requests[slot] = state

    def _set_logical_rows(self, slot, length):
        self.req_to_host_pool[slot, :length] = torch.arange(length, device=self.device)

    @requires_healthy_device
    def publish_pd_snapshot(self, req):
        if not self.handoff:
            return None
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        try:
            self.handoff.publish(req)
        except DrainError:
            raise
        except (BufferError, KeyError, RuntimeError, ValueError, OSError) as exc:
            return f"DataSystem snapshot publication failed: {exc}"
        return None

    @requires_healthy_device
    def accept_pd_snapshot(self, req):
        if self.handoff:
            try:
                return self.handoff.accept(req)
            except DrainError:
                raise
            except (BufferError, KeyError, RuntimeError, ValueError, OSError) as exc:
                return True, f"DataSystem snapshot import failed: {exc}"
        return True, None

    def poll_pd_snapshot(self, req, native_failed):
        if self.handoff:
            return self.handoff.poll(req, native_failed)
        return "native"

    @requires_healthy_device
    def publish_finished_prefill(self, req):
        keys = self._prefix_keys(req, req.extend_end)
        if not keys:
            return
        n = len(keys) * self.page_size
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        logical = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :n].long()
        physical = self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
            logical
        )
        return self._write_rows(
            RequestPages(None, self.transfer, req.rid),
            0,
            physical.cpu(),
            self.kv_layers,
            keys=keys,
            logical_rows=logical.cpu(),
        )

    @requires_healthy_device
    def admit_request_into_staging(self, req):
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        slot = req.kv.req_pool_idx
        logical = self.req_to_token_pool.req_to_token[slot, : req.extend_end].long()
        physical = self.mem_pool_device.translate_loc_from_full_to_hisparse_device(
            logical
        )
        start = device_module.Event()
        start.record()
        if self.c4_storage is not None:
            if physical.numel() != logical.numel() // self.compress_ratio:
                raise ValueError("invalid C4 compressed prefill length")
            self._admit(req, physical.cpu(), self.kv_layers, ())
        else:
            self._admit(req, physical.cpu(), self.kv_layers, logical.cpu())
        self._set_logical_rows(slot, physical.numel())
        finish = device_module.Event()
        finish.record()
        req.hisparse_staging = True
        move([HiSparseAct(start, finish, req)], self.ack_staging_queue)

    @requires_healthy_device
    def admit_request_direct(self, req):
        if self.c4_storage is not None:
            raise ValueError("private DataSystem C4 rows cannot be used for P/D")
        slot = req.kv.req_pool_idx
        length = self.host_token_len(req.kv.kv_allocated_len)
        if slot not in self.requests:
            suffix = length - self.pd_prefix_tokens(req)
            indices = self.req_to_host_pool[slot, :suffix].cpu()
            logical = self.req_to_token_pool.req_to_token[slot, :length].cpu()
            self._admit(req, indices, self.mem_pool_host.kv_buffer, logical)
        elif self.handoff is None or self.requests[
            slot
        ].handoff_key != self.handoff.key(req):
            raise RuntimeError(
                "DataSystem direct admission found an occupied request slot"
            )
        elif self.requests[slot].direct_ready:
            return
        try:
            super().admit_request_direct(req)
        finally:
            if length <= self.device_buffer_size:
                try:
                    event = device_module.Event()
                    event.record()
                    event.synchronize()
                except BaseException as exc:
                    raise DrainError("PD ingress preload did not drain") from exc
        allocated = self.mem_pool_host.allocated_host_indices(
            self.req_to_host_pool, slot, self.req_to_host_pool_allocated_len[slot]
        )
        if allocated.numel():
            self.mem_pool_host.free(allocated)
        self.req_to_host_pool_allocated_len[slot] = 0
        self._set_logical_rows(slot, length)
        self.requests[slot].direct_ready = True

    def _preload_to_device_buffer(self, req):
        slot = req.kv.req_pool_idx
        state = self.requests[slot]
        if not state.pd_prefix_len:
            return super()._preload_to_device_buffer(req)
        targets = self.req_to_device_buffer[slot, : state.length].tolist()
        plan = [(slot, pos, target) for pos, target in enumerate(targets)]
        for layer in self.kv_layers:
            self._apply_plan(plan, layer)

    @requires_healthy_device
    def prepare_graph_capture(self, batch_size: int) -> None:
        if self.mapped_reader is None:
            raise RuntimeError("DataSystem graph capture requires mapped history")
        # Dummy slots have no lease. Replay writes raw_bs before the kernel runs.
        self.num_real_reqs.zero_()

    @requires_healthy_device
    def prepare_decode(self, batch_size: int) -> None:
        super().prepare_decode(batch_size)
        if self.mapped_reader is not None:
            self.mapped_reader.before_forward()

    def alloc_device_buffer(self, req):
        if self._c4_slots:
            self.requests[req.kv.req_pool_idx].reserved_row = None
        return super().alloc_device_buffer(req)

    def _active_c4_rows(self, seq_lens, seq_lens_cpu):
        if not self._c4_slots:
            return super()._active_c4_rows(seq_lens, seq_lens_cpu)
        if seq_lens_cpu.device.type != "cpu" or seq_lens_cpu.shape != seq_lens.shape:
            raise ValueError("C4 decode needs the scheduler's matching CPU lengths")
        active = [
            i
            for i, n in enumerate(seq_lens_cpu.tolist())
            if n % self.compress_ratio == 0
        ]
        if not active:
            return None
        if len(active) == seq_lens.numel():
            return slice(None)
        indices = torch.tensor(
            active, device="cpu", dtype=torch.long, pin_memory=seq_lens.is_cuda
        )
        return indices.to(device=seq_lens.device, non_blocking=True)

    def _c4_backup_rows(self, pending):
        # C4 allocates the entire buffer once. The last slot is reused, its bytes change.
        table = self.req_to_device_buffer
        rows = [None] * len(pending)
        missing, slots, hot = [], [], []
        for i, (slot, pos) in enumerate(pending):
            cached = self.requests[slot].reserved_row
            if (
                pos >= self.device_buffer_size
                and cached is not None
                and cached[0] is table
                and cached[1] == slot
            ):
                rows[i] = cached[2]
            else:
                missing.append(i)
                slots.append(slot)
                hot.append(min(pos, self.device_buffer_size))
        if missing:
            fetched = table[slots, hot].tolist()
            for i, slot, pos, src in zip(missing, slots, hot, fetched, strict=True):
                rows[i] = src
                if pos == self.device_buffer_size:
                    self.requests[slot].reserved_row = table, slot, src
        stats = self._page_source.snapshot.stats
        if stats is not None:
            stats["c4_slot_fetch_batches"] += int(bool(missing))
            stats["c4_slot_fetch_rows"] += len(missing)
            stats["c4_slot_hits"] += len(pending) - len(missing)
        return rows

    @requires_healthy_device
    def _eager_backup_previous_token(
        self, seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
    ):
        pending = []
        for slot, length in zip(req_pool_indices_cpu.tolist(), seq_lens_cpu.tolist()):
            if self._skip_first_backup[slot]:
                self._skip_first_backup[slot] = False
                continue
            previous = length - 1
            if self.c4_storage is not None:
                previous, remainder = divmod(previous, self.compress_ratio)
                if remainder:
                    continue
            if previous != self.requests[slot].length:
                pending.append((slot, previous - 1))
        if not pending:
            return
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        if self._c4_slots:
            rows = self._c4_backup_rows(pending)
        else:
            slots, positions = zip(*pending)
            hot = [min(pos, self.device_buffer_size) for pos in positions]
            rows = self.req_to_device_buffer[list(slots), hot].tolist()
        for (slot, pos), src in zip(pending, rows):
            self._write_rows(self.requests[slot], pos, [src], self.kv_layers, decode=True)
            if self.mapped_reader is not None:
                self.mapped_reader.append(slot, self.requests[slot], src, self.kv_layers)
            self.req_to_host_pool[slot, pos] = pos

    @requires_healthy_device
    def _run_swap_in_kernel(
        self,
        req_pool_indices,
        compressed_seq_lens,
        top_k_result,
        layer_id,
        record_plan=False,
    ):
        n = req_pool_indices.numel()
        self._miss_count[:n].zero_()
        try:
            result = super()._run_swap_in_kernel(
                req_pool_indices,
                compressed_seq_lens,
                top_k_result,
                layer_id,
                record_plan=True,
            )
            if not n:
                return result
            if self.mapped_reader is not None:
                self.mapped_reader.consume(
                    (layer_id, *self._prefetch_groups.get(layer_id, ())),
                    req_pool_indices,
                    self.num_real_reqs,
                    self._miss_count[:n],
                    self._miss_src[:n],
                    self._miss_dst[:n],
                    result,
                )
                return result
            if self._use_indexer_queue:
                if self.indexer_queue is None:
                    from hisparse_onload.indexer_queue import IndexerQueue

                    self.indexer_queue = IndexerQueue(
                        self.device, self.req_to_host_pool.shape[0], self.top_k
                    )
            plan = export_miss_plan(
                self._miss_src[:n],
                self._miss_dst[:n],
                self._miss_count[:n],
                req_pool_indices,
                self._plan_columns,
                self.indexer_queue if self._use_indexer_queue else None,
                snapshot=self._page_source.snapshot,
                array_min=self._page_source.native_rows_min,
            )
        except DrainError:
            raise
        except Exception as exc:
            raise DrainError("CUDA did not confirm the HiSparse miss plan") from exc
        try:
            followers = self._prefetch_groups.get(layer_id, ())
            if followers and (
                len(plan) == 0
                or self._page_source.layer_batch.allows(len(plan), len(followers) + 1)
            ):
                self._page_source.gather(self.requests, plan, layer_id, followers)
            else:
                self._apply_plan(plan, layer_id)
                for skip in followers:
                    self._apply_plan(plan, skip)
        except DrainError:
            raise
        except Exception:
            evicted = defaultdict(list)
            for slot, source, _ in plan:
                evicted[int(slot)].append(int(source))
            for slot, sources in evicted.items():
                identities = self.req_device_buffer_tokens[
                    layer_id, slot, : self.device_buffer_size
                ]
                failed = identities.new_tensor(sources)
                identities.masked_fill_(torch.isin(identities, failed), -1)
            raise
        return result

    @requires_healthy_device
    def swap_in_selected_pages(
        self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id
    ):
        if self._pool_layer_index is not None:
            layer_id = self._pool_layer_index[layer_id]
        if self._is_shared_index_layer[layer_id]:
            if layer_id not in self._ready_shared_layers:
                raise RuntimeError("DataSystem shared-index anchor did not complete")
            return self.top_k_device_locs_buffer[
                : req_pool_indices.numel(), : self.top_k
            ]
        self._ready_shared_layers = ()
        result = self._run_swap_in_kernel(
            req_pool_indices, compressed_seq_lens, top_k_result, layer_id
        )
        self._ready_shared_layers = self._prefetch_groups.get(layer_id, ())
        return result

    @requires_healthy_device
    def release_request(self, req):
        slot = req.kv.req_pool_idx
        if self.mapped_reader is not None and self.mapped_reader.drop(
            slot, self.decode_producer_stream, self.requests.get(slot)
        ):
            self.requests.pop(slot, None)
        super().release_request(req)
        self.cancel_pd_receive(req)
        state = self.requests.get(slot)
        if state:
            state.close()
            del self.requests[slot]

    @requires_healthy_device
    def destroy(self):
        try:
            source = vars(self).get("_page_source")
            if source is not None:
                source.close()
        except DrainError:
            raise
        except BaseException:
            self._destroy_drained()
            raise
        self._destroy_drained()

    def _destroy_drained(self):
        if self.handoff:
            self.handoff.close()
        for slot, state in list(self.requests.items()):
            if self.mapped_reader is None or not self.mapped_reader.drop(
                slot, self.decode_producer_stream, state
            ):
                state.release_drained()
        self.requests.clear()
        if self.mapped_reader is not None:
            self.mapped_reader.poll(drain=True)
        for prefix in self._pd_prefixes.values():
            for hold in prefix:
                hold.release()
        self._pd_prefixes.clear()
        if self.transfer.profile:
            logger.info("DataSystem HiSparse transfers %s", self.transfer.stats())
            if self.mapped_reader is not None:
                logger.info("DataSystem HiSparse mappings %s", self.mapped_reader.stats())
            if self.indexer_queue is not None:
                logger.info("DataSystem HiSparse exports %s", self.indexer_queue.counts)
            elif "_page_source" in vars(self):
                logger.info(
                    "DataSystem HiSparse plans %s", self._page_source.snapshot.stats
                )
        cache = getattr(self.transfer, "host_cache", None)
        if cache is not None:
            cache.close()
        release = getattr(self.store, "release_native_reads", None)
        if release is not None:
            release()
        super().destroy()
