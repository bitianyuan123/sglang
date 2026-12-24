"""HiSparse DSA page I/O. Logical request slots belong to the coordinator."""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property

import torch
from hisparse_onload import DrainError, PageTransfer
from hisparse_onload.async_seal import DeferredSeals
from hisparse_onload.batch_groups import gather_scoped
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

    def extent_count(self, layout, remaining):
        page_bytes = layout.page_bytes
        return min(
            self.extent_pages,
            remaining // layout.page_rows,
            min(self.transfer.store.window_bytes, 64 << 20) // page_bytes,
        )

    def write_extent(self, name, tensor, layout, rows, count):
        width = layout.page_rows
        pairs = [
            list(zip(rows[i : i + width], range(width), strict=True))
            for i in range(0, count * width, width)
        ]
        return self.transfer.write_extent(
            name, tensor, layout, layout, pairs, layout.page_bytes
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


def export_miss_plan(sources, targets, counts, slots, columns, queue=None):
    if queue is not None:
        return queue.export(sources, targets, counts, slots=slots)
    valid = columns < counts[:, None]
    positions = slots[:, None].expand_as(sources)
    return torch.stack((positions, sources, targets), dim=-1)[valid].tolist()


class DataSystemPageSource:
    def __init__(self, transfer, row_layout, kv_layers):
        self.transfer = transfer
        self.store = transfer.store
        self.batch_layers = (
            os.getenv("HISPARSE_BATCH_SHARED_LAYERS") == "1"
            and transfer.scoped_reads
            and transfer.host_cache is None
            and transfer.staged_cache is None
        )
        self.kv_layers = kv_layers
        self.row_layout = row_layout
        self.page_size = row_layout.page_rows
        self.item_size_bytes = row_layout.page_bytes // self.page_size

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
                    n = state.extent_count(self.row_layout, length - consumed)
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
                    decode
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
                    self.page_size * self.item_size_bytes,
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
        for key, tail, seal_id in completed:
            state.seals = self._write_pipeline.seals

            def install(ref, key=key):
                state.pages[key] = state.transfer, ref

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
            return RequestPages(owner, self.transfer.for_store(owner.store), request_id)
        except BaseException:
            owner.close()
            raise

    def gather(self, requests, plan, layer, followers=()):
        pipeline = vars(self).get("_write_pipeline")
        if pipeline is not None and pipeline.seals.depth:
            pipeline.seals.poll()
        groups = defaultdict(list)
        targets = {}
        layers = (layer, *followers)
        capacity = min(self.kv_layers[i].shape[0] for i in layers)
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
                item = (ref, dst, self.row_layout, self.row_layout, pairs)
                reader = ref if isinstance(ref, PrivateTail) else transfer
                reads.append((reader, state.request_id, item))
        gather_scoped(reads, disjoint=not followers)
