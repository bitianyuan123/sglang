"""HiSparse DSA page I/O. Logical request slots belong to the coordinator."""

from __future__ import annotations

import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from threading import local

import numpy as np
import torch
from hisparse_onload import DrainError, PageTransfer
from hisparse_onload.async_seal import DeferredSeals
from hisparse_onload.batch_groups import SharedLayerBatch, gather_scoped
from hisparse_onload.prefix_snapshot import PrefixLookup
from hisparse_onload.private_tail import PrivateTail
from hisparse_onload.write_pipeline import WritePipeline

logger = logging.getLogger(__name__)


@dataclass
class RequestPages:
    owner: object
    transfer: PageTransfer
    request_id: str
    pages: dict = field(default_factory=dict)
    length: int = 0
    pd_prefix_len: int = 0
    holds: list = field(default_factory=list)
    handoff_key: tuple | None = None
    inherited: PageTransfer | None = None
    direct_ready: bool = False
    retired: list = field(default_factory=list)
    seals: DeferredSeals | None = None
    extent_pages: int = 1
    row_indexes: dict | None = None
    reserved_row: tuple[torch.Tensor, int, int] | None = field(
        default=None, repr=False, compare=False
    )

    def clear_indexes(self):
        self.reserved_row = None
        tables, self.row_indexes = self.row_indexes, {}
        for table in (tables or {}).values():
            try:
                table.clear()
            except Exception as exc:
                logger.warning(
                    "DataSystem row index cleanup failed: %s", type(exc).__name__
                )

    def index_pages(self, keys, page_size):
        if not self.row_indexes:
            return
        try:
            for layer, page in keys:
                transfer, ref = self.pages[layer, page]
                valid = min(page_size, self.length - page * page_size)
                self.row_indexes[layer].set(page, transfer, ref, (1 << valid) - 1)
        except Exception as exc:
            self.clear_indexes()
            logger.warning("DataSystem row index update failed: %s", type(exc).__name__)

    def extent_count(self, layout, remaining):
        page_bytes = layout.page_bytes
        return min(
            self.extent_pages,
            remaining // layout.page_rows,
            min(self.transfer.store.window_bytes, 64 << 20) // page_bytes,
        )

    def write_extent(self, name, tensor, layout, rows, count, *, storage_layout=None):
        target = storage_layout or layout
        width = layout.page_rows
        pairs = [
            list(zip(rows[i : i + width], range(width), strict=True))
            for i in range(0, count * width, width)
        ]
        return self.transfer.write_extent(
            name, tensor, layout, target, pairs, target.page_bytes
        )

    def drain_retired(self):
        while self.retired:
            transfer, ref = self.retired[-1]
            if getattr(transfer, "host_cache", None) is not None:
                transfer.discard_ref(ref, self.owner.discard)
            else:
                self.owner.discard(ref)
            self.retired.pop()

    def close(self):
        try:
            if self.seals is not None:
                if hasattr(self.seals, "drain_store"):
                    self.seals.drain_store(self.transfer.store)
                else:
                    self.seals.drain()
        finally:
            self.release_drained()

    def release_drained(self):
        self.seals = None
        self.reserved_row = None
        if self.row_indexes:
            self.clear_indexes()
        if self.inherited is not None:
            self.inherited.discard_host_cache()
            self.inherited.store.close()
            self.inherited = None
        self.transfer.discard_host_cache()
        limit = getattr(self.owner, "max_close_batch_size", None)
        if type(limit) is int:
            size = int(os.environ.get("HISPARSE_CLOSE_BATCH_SIZE", "256"))
            if not 1 <= size <= limit:
                raise ValueError("invalid DataSystem close batch size")
            self.owner.close(batch_size=size)
        else:
            self.owner.close()
        self.retired.clear()
        self.release_holds()
        self.pages.clear()

    def release_holds(self):
        while self.holds:
            self.holds[-1].release()
            self.holds.pop()


class MissPlanSnapshot:
    """Copy one bounded plan before selecting rows on the host."""

    def __init__(self, profile):
        self.limit = int(os.environ.get("HISPARSE_SGLANG_PLAN_BYTES", 128 << 10))
        if self.limit < 0:
            raise ValueError("HISPARSE_SGLANG_PLAN_BYTES must be nonnegative")
        self.stats = Counter() if profile else None
        self.scratch = local()

    def read(self, sources, targets, counts, slots, *, array_min=0):
        batch, width = sources.shape
        if (
            targets.shape != sources.shape
            or slots.shape != (batch,)
            or counts.shape != (batch,)
        ):
            raise ValueError("Inconsistent DataSystem miss plan")
        size = batch * (12 * width + 4 + slots.element_size())
        if (
            size > self.limit
            or sources.dtype != torch.int64
            or targets.dtype != torch.int32
            or counts.dtype != torch.int32
            or slots.dtype not in (torch.int32, torch.int64)
            or not slots.is_contiguous()
            or sources.stride(-1) != 1
        ):
            if self.stats is not None:
                self.stats["compact_plans"] += 1
            return None
        if sources.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DataSystem miss export requires eager execution")
        # Pack bytes without converting 64-bit token positions or request IDs.
        packed = torch.cat(
            (
                sources.view(torch.int32).flatten(),
                slots.view(torch.int32),
                targets.flatten(),
                counts,
            )
        )
        if packed.is_cuda:
            host = getattr(self.scratch, "host", None)
            if host is None or host.numel() < packed.numel():
                host = torch.empty_like(packed, device="cpu", pin_memory=True)
                self.scratch.host = host
            packed = host[: packed.numel()].copy_(packed)
        if self.stats is not None:
            self.stats["packed_plans"] += 1
            self.stats["packed_input_bytes"] += size
        words = packed.numpy()
        lengths = words[-batch:]
        used = int(lengths.max(initial=0))
        shortest = int(lengths.min(initial=used))
        if used > width or shortest < 0:
            raise ValueError("Invalid DataSystem miss counts")
        if not used:
            return []
        end = 2 * batch * width
        start = end + batch * (slots.element_size() // 4)
        src = words[:end].view(np.int64).reshape(batch, width)
        ids = words[end:start].view(np.int64 if slots.element_size() == 8 else np.int32)
        dst = words[start:-batch].reshape(batch, width)
        if array_min and shortest == used and batch * used >= array_min:
            result = np.empty((batch, used, 3), dtype=np.int64)
            result[:, :, 0] = ids[:, None]
            result[:, :, 1] = src[:, :used]
            result[:, :, 2] = dst[:, :used]
            if self.stats is not None:
                self.stats["uniform_miss_plans"] += 1
            return result.reshape(-1, 3)
        rows, cols = np.nonzero(np.arange(used) < lengths[:, None])
        result = np.column_stack((ids[rows], src[rows, cols], dst[rows, cols]))
        if array_min and len(result) >= array_min:
            return result
        return result.tolist()


def export_miss_plan(
    sources, targets, counts, slots, columns, queue=None, *, snapshot=None, array_min=0
):
    if queue is not None:
        plan = queue.export(sources, targets, counts, slots=slots)
        if array_min and len(plan) >= array_min:
            return np.ascontiguousarray(plan, dtype=np.int64)
        return plan
    if snapshot is not None:
        plan = snapshot.read(sources, targets, counts, slots, array_min=array_min)
        if plan is not None:
            return plan
    valid = columns < counts[:, None]
    positions = slots[:, None].expand_as(sources)
    selected = torch.stack((positions, sources, targets), dim=-1)[valid]
    if array_min and len(selected) >= array_min:
        return np.ascontiguousarray(selected.cpu().numpy(), dtype=np.int64)
    return selected.tolist()


class DataSystemPageSource:
    def __init__(self, transfer, row_layout, kv_layers, *, c4=None):
        self.transfer = transfer
        self.store = transfer.store
        self.snapshot = MissPlanSnapshot(transfer.profile)
        self.c4 = c4
        self.c4_prefill_tail = (
            c4 is not None and os.getenv("HISPARSE_SGLANG_C4_TAIL", "0") == "1"
        )
        self.storage_layout = row_layout if c4 is None else c4.storage
        self._write_options = {} if c4 is None else {"storage_layout": c4.storage}
        self.layer_batch = SharedLayerBatch(transfer, self.storage_layout)
        self.native_rows_min = (
            getattr(transfer, "native_rows_min", 0)
            if getattr(transfer, "native_rows", False) is True
            and not getattr(transfer, "request_affinity", False)
            and callable(getattr(transfer, "try_native_rows", None))
            else 0
        )
        self.native_index = (
            bool(self.native_rows_min)
            and getattr(transfer, "native_index", False) is True
            and callable(getattr(transfer, "new_row_index", None))
        )
        self.kv_layers = kv_layers
        self.row_layout = row_layout
        self.page_size = row_layout.page_rows
        self.rows_per_entry = 1 if c4 is None else self.page_size
        self.entry_bytes = row_layout.page_bytes * self.rows_per_entry // self.page_size

    def close(self):
        pipeline = vars(self).get("_write_pipeline")
        if pipeline is not None:
            pipeline.close()

    @cached_property
    def _write_pipeline(self):
        return WritePipeline()

    def append(self, state, start, rows, tensors, *, keys=(), publish=None, decode=False):
        if start != state.length:
            raise ValueError(f"DataSystem append at {start} after {state.length} rows")
        if self.c4 is not None and (keys or state.inherited is not None):
            raise ValueError("DataSystem C4 pages are request-private")
        length = len(rows)
        if decode and self._write_pipeline.seals.depth:
            self._write_pipeline.seals.poll()
        state.drain_retired()
        changes = {}
        completed = []
        if keys:
            lookup = PrefixLookup(self.store, keys[start // self.page_size :])
            published = lookup.manifests()
        consumed = 0
        while consumed < length:
            page, offset = divmod(start + consumed, self.page_size)
            count = min(length - consumed, self.page_size - offset)
            shared = page < len(keys) and offset == 0 and count == self.page_size
            if state.extent_pages > 1 and not decode:
                if shared and published[keys[page]] is None:
                    # Reuse a verified public prefix. New history is request-private.
                    keys = ()
                    shared = False
                if not shared and not offset:
                    n = state.extent_count(self.storage_layout, length - consumed)
                    if n > 1:
                        span = rows[consumed : consumed + n * self.page_size]
                        if isinstance(span, torch.Tensor):
                            span = span.tolist()
                        for layer in self.kv_layers:
                            refs = state.write_extent(
                                f"kv{layer}_{page}_{n}",
                                tensors[layer],
                                self.row_layout,
                                span,
                                n,
                                storage_layout=self.storage_layout,
                            )
                            for i, ref in zip(range(n), refs, strict=True):
                                changes[layer, page + i] = state.transfer, ref
                        consumed += n * self.page_size
                        continue
            transfer = self.transfer if shared else state.transfer
            op_id = keys[page] if shared else f"page{page}_{offset}_{count}"
            sources = rows[consumed : consumed + count]
            if isinstance(sources, torch.Tensor):
                sources = sources.tolist()
            pairs = list(zip(sources, range(offset, offset + count)))
            if shared:
                shards = publish(op_id, published[op_id], pairs, consumed, count)
                if shards is not None and state.owner is not None:
                    try:
                        hold = lookup.retain(op_id)
                    except KeyError:
                        shards = None
                    else:
                        state.holds.append(hold)
                        shards = hold
                if shards is None:
                    if state.owner is None:
                        return page * self.page_size
                    keys = ()
                    continue
            else:
                layers = (
                    (
                        f"kv{layer}",
                        tensors[layer],
                        state.pages.get((layer, page), (None, None))[1],
                    )
                    for layer in self.kv_layers
                )
                tail_valid = None
                if (
                    (decode or self.c4_prefill_tail)
                    and offset + count < self.page_size
                    and getattr(transfer, "tail_pool", None)
                ):
                    tail_valid = (1 << (offset + count)) - 1
                inherited = state.inherited
                fork = (
                    offset
                    and inherited is not None
                    and start + consumed == state.pd_prefix_len
                )
                shards = self._write_pipeline.write_layers(
                    transfer,
                    op_id,
                    layers,
                    self.row_layout,
                    pairs,
                    self.storage_layout.page_bytes,
                    tail_valid=tail_valid,
                    base_store=inherited.store if fork else None,
                    complete=(
                        decode
                        and offset + count == self.page_size
                        and (
                            inherited is not None
                            or (
                                not state.direct_ready
                                and not state.pd_prefix_len
                                and state.handoff_key is None
                            )
                        )
                    ),
                    **self._write_options,
                )
            for layer in self.kv_layers:
                role = f"kv{layer}"
                ref = shards[role]
                changes[layer, page] = transfer, ref
                if isinstance(ref, PrivateTail) and ref.complete:
                    completed.append(((layer, page), ref, op_id + role))
            consumed += count
        for key, (_, ref) in changes.items():
            previous = state.pages.get(key)
            if (
                previous
                and previous[0] is state.transfer
                and previous[1] != ref
                and not isinstance(previous[1], PrivateTail)
            ):
                state.retired.append(previous)
        state.pages.update(changes)
        state.length += length
        if state.row_indexes:
            state.index_pages(changes, self.page_size)
        for key, tail, seal_id in completed:
            state.seals = self._write_pipeline.seals

            def install(ref, key=key, tail=tail):
                if state.pages.get(key, (None, None))[1] is not tail:
                    return
                state.pages[key] = state.transfer, ref
                if state.row_indexes:
                    state.index_pages((key,), self.page_size)

            state.seals.submit(tail, seal_id, install)
        if state.retired:
            try:
                state.drain_retired()
            except DrainError:
                raise
            except (OSError, RuntimeError, BufferError):
                logger.warning("Retry HiSparse superseded page cleanup before the next append")

    def new_request(self, request_id):
        owner = self.store.private_request()
        try:
            state = RequestPages(owner, self.transfer.for_store(owner.store), request_id)
            if self.c4 is not None:
                state.extent_pages = self.store.extent_pages
            return state
        except BaseException:
            owner.close()
            raise

    def prepare_indexes(self, state):
        if not self.native_index or state.row_indexes is not None:
            return
        state.row_indexes = {}
        try:
            for layer in self.kv_layers:
                table = self.transfer.new_row_index(self.storage_layout)
                if table is None:
                    state.clear_indexes()
                    return
                state.row_indexes[layer] = table
        except Exception as exc:
            state.clear_indexes()
            logger.warning("DataSystem row index unavailable: %s", type(exc).__name__)
            return
        state.index_pages(state.pages, self.page_size)

    def _selected_indexes(self, requests, plan, layers):
        selected = {}
        for slot in np.unique(plan[:, 0]).tolist():
            state = requests[slot]
            if state.row_indexes is None:
                self.prepare_indexes(state)
            if not state.row_indexes:
                return None
            selected[slot] = state.row_indexes
        return [
            {slot: tables[layer] for slot, tables in selected.items()}
            for layer in layers
        ]

    def _try_native_rows(self, requests, plan, layers):
        def lookup(index, slot, page, mask, highest):
            state = requests[slot]
            if not 0 <= page * self.page_size + highest < state.length:
                raise ValueError("HiSparse miss points outside committed request rows")
            return state.pages[layers[index], page]

        targets = []
        for index in layers:
            tensor = self.kv_layers[index]
            if (
                not tensor.is_contiguous()
                or tensor.nbytes != tensor.shape[0] * self.entry_bytes
            ):
                return False
            targets.append((tensor.view(-1).view(torch.uint8), self.row_layout))
        options = {}
        if self.native_index:
            indexes = self._selected_indexes(requests, plan, layers)
            if indexes is not None:
                options["indexes"] = indexes
        return self.transfer.try_native_rows(
            plan, targets, lookup, None, layout=self.storage_layout, **options
        )

    def gather(self, requests, plan, layer, followers=()):
        pipeline = vars(self).get("_write_pipeline")
        if pipeline is not None and pipeline.seals.depth:
            pipeline.seals.poll()
        if len(plan) == 0:
            return
        layers = (layer, *followers)
        capacity = min(self.kv_layers[i].shape[0] for i in layers) * self.rows_per_entry
        if isinstance(plan, np.ndarray):
            if plan[:, 2].min() < 0 or plan[:, 2].max() >= capacity:
                raise ValueError("HiSparse hot slot is out of bounds")
            if (
                self.native_rows_min
                and len(plan) >= self.native_rows_min
                and self._try_native_rows(requests, plan, layers)
            ):
                return
            plan = plan.tolist()
        groups = defaultdict(list)
        targets = {}
        for slot, source, target in plan:
            state = requests[slot]
            if not 0 <= source < state.length:
                raise ValueError("HiSparse miss points outside committed request rows")
            if not 0 <= target < capacity:
                raise ValueError("HiSparse hot slot is out of bounds")
            if target in targets:
                if targets[target] != (slot, source):
                    raise ValueError("Conflicting HiSparse rows target the same hot slot")
                continue
            targets[target] = (slot, source)
            page, offset = divmod(source, self.page_size)
            groups[slot, page].append((offset, target))
        reads = []
        for index in layers:
            dst = self.kv_layers[index]
            for (slot, page), pairs in groups.items():
                state = requests[slot]
                transfer, ref = state.pages[index, page]
                item = (ref, dst, self.storage_layout, self.row_layout, pairs)
                reader = ref if isinstance(ref, PrivateTail) else transfer
                reads.append((reader, state.request_id, item))
        gather_scoped(reads, disjoint=not followers)
