"""Stable device tables for local DataSystem DSA history and each active partial page."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from threading import get_ident

import torch
from hisparse_onload import DrainError
from hisparse_onload.mapped_history import MappedHistoryPool


@dataclass
class _Binding:
    table: torch.Tensor
    leases: list = field(default_factory=list)
    tail: torch.Tensor | None = None
    length: int = 0


@dataclass
class _Retired:
    binding: _Binding
    state: object
    event: object


class MappedDSAReader:
    """Only update bindings outside decode, ordered after the previous consumer."""

    def __init__(self, coordinator, budget):
        c = coordinator
        self.width, self.page_size = c.item_size_bytes, c.page_size
        self.k = c.top_k
        self.layers = {layer: i for i, layer in enumerate(c.kv_layers)}
        if any(
            getattr(c.transfer, key, None) is not None
            for key in (
                "tail_pool",
                "staged_cache",
                "staged_pipeline",
                "host_cache",
                "row_cache",
                "pull",
            )
        ):
            raise ValueError("mapped history requires a dedicated DataSystem session")
        if budget + self.page_size * self.width > c.store.window_bytes:
            raise ValueError("leave at least one page of SDK window for writes")
        self.pool = MappedHistoryPool(device=c.device, budget_bytes=budget)
        self.device = self.pool.device
        self.buffers = {}
        for layer, buf in c.kv_layers.items():
            if (
                buf.device != self.device
                or not buf.is_contiguous()
                or buf.nbytes != buf.shape[0] * self.width
            ):
                raise ValueError("mapped HiSparse needs dense MLA device rows")
            self.buffers[layer] = buf.view(torch.uint8).view(-1)
        self.slots, self.capacity = c.req_to_host_pool.shape
        self.pages = (self.capacity + self.page_size - 1) // self.page_size
        self.tables = torch.zeros(
            (len(self.layers), self.slots), dtype=torch.int64, device=self.device
        )
        self.lengths = torch.zeros(self.slots, dtype=torch.int64, device=self.device)
        self.addresses = torch.empty_like(c._miss_src)
        self.owners = torch.zeros(
            max(t.shape[0] for t in c.kv_layers.values()),
            dtype=torch.int32,
            device=self.device,
        )
        self.status = torch.zeros((), dtype=torch.int32, device=self.device)
        self.active = {}
        self.retired = deque()
        self.retire_limit = min(32, self.slots)
        self.retire_waits = self.retire_peak = self.retire_count = 0
        self.quarantined = self.failed = False
        self.stream = torch.cuda.current_stream(self.device) if self.pool.cuda else None
        self.owner = get_ident()
        self.mapped_pages = self.tail_rows = 0

    def _check_owner(self):
        if self.owner != get_ident():
            raise RuntimeError("mapped coordinator changed scheduler thread")
        if self.quarantined:
            raise DrainError("mapped history remains quarantined")

    def _fence(self, producer=None):
        self._check_owner()
        if self.pool.cuda:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("change mapped history outside capture")
            stream = torch.cuda.current_stream(self.device)
            if stream != self.stream:
                stream.wait_stream(self.stream)
            if producer is not None and producer != self.stream and producer != stream:
                stream.wait_stream(producer)
            self.stream = stream

    def before_forward(self):
        if self.failed:
            raise RuntimeError("DataSystem address table update failed")
        self._fence()
        if self.retired:
            self.poll()

    def admit(self, slot, state, rows, tensors):
        if not 0 <= slot < self.slots or slot in self.active:
            raise ValueError("invalid or occupied mapped request slot")
        self._fence()
        if self.retired:
            self.poll()
        first = _Binding(
            torch.zeros(
                (len(self.layers), self.pages), dtype=torch.int64, device=self.device
            )
        )
        self.active[slot] = first
        try:
            self._update(first, slot, state, rows, tensors)
            self.tables[:, slot].copy_(self._addresses(first.table))
        except BaseException:
            self.drop(slot)
            self.poll(drain=True)
            raise

    def append(self, slot, state, row, tensors):
        try:
            binding = self.active[slot]
            if state.length != binding.length + 1:
                raise RuntimeError("non-contiguous mapped DataSystem append")
            self._fence()
            self._update(binding, slot, state, [row], tensors)
        except BaseException:
            self.failed = True
            raise

    def _addresses(self, tensor):
        return torch.tensor(
            [t.data_ptr() for t in tensor.unbind()], dtype=torch.int64, device="cpu"
        )

    def _update(self, binding, slot, state, rows, tensors):
        if self.quarantined or not binding.length <= state.length <= self.capacity:
            raise ValueError("invalid mapped request length or quarantined reader")
        first = binding.length // self.page_size
        end, partial = divmod(state.length, self.page_size)
        if end > first:
            groups = defaultdict(list)
            for layer, index in self.layers.items():
                for page in range(first, end):
                    transfer, ref = state.pages[layer, page]
                    if ref.size != self.page_size * self.width:
                        raise ValueError("DataSystem MLA page size mismatch")
                    groups[transfer.store].append((index, page - first, ref))
            aliases = torch.empty(
                (len(self.layers), end - first), dtype=torch.int64, device="cpu"
            )
            for store, items in groups.items():
                refs = [r for _, _, r in items]
                try:
                    hold = self.pool.bind_addresses(store, refs)
                except BufferError:
                    if not self.retired:
                        raise
                    self.poll(drain=True)
                    hold = self.pool.bind_addresses(store, refs)
                binding.leases.append(hold)
                for (index, page, _), ptr in zip(items, hold.addresses, strict=True):
                    aliases[index, page] = ptr
            binding.table[:, first:end].copy_(aliases)
            self.mapped_pages += (end - first) * len(self.layers)
        if partial:
            if binding.tail is None:
                binding.tail = torch.empty(
                    (len(self.layers), self.page_size, self.width),
                    dtype=torch.uint8,
                    device=self.device,
                )
            count = min(partial, len(rows))
            if partial > count and binding.length == 0:
                raise ValueError("incomplete initial DataSystem partial page")
            if count == partial:
                binding.table[:, end].copy_(self._addresses(binding.tail))
            for layer, index in self.layers.items():
                source = tensors[layer].view(torch.uint8).view(-1, self.width)
                if count == 1:
                    src = source[int(rows[-1])].unsqueeze(0)
                else:
                    loc = torch.as_tensor(
                        rows[-count:], device=source.device, dtype=torch.int64
                    )
                    src = source.index_select(0, loc)
                binding.tail[index, partial - count : partial].copy_(
                    src, non_blocking=src.is_cuda
                )
            self.tail_rows += count * len(self.layers)
        binding.length = state.length
        self.lengths[slot].fill_(state.length)

    def consume(self, layers, slots, real, counts, sources, targets, result):
        from sglang.srt.managers.hisparse_mapped_kernels import gather

        n = slots.numel()
        if not n:
            return
        if self.quarantined or self.failed or n > self.slots:
            raise RuntimeError("mapped reader unavailable or oversized batch")
        if (
            slots.ndim != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or real.numel() != 1
            or counts.shape != (n,)
            or sources.shape != (n, self.k)
            or targets.shape != sources.shape
            or sources.dtype != torch.int64
            or any(t.dtype != torch.int32 for t in (real, counts, targets))
            or any(
                not t.is_contiguous() or t.device != self.device
                for t in (slots, real, counts, sources, targets)
            )
        ):
            raise ValueError("invalid HiSparse RecordMissPlan buffers")
        if self.pool.cuda and not torch.cuda.is_current_stream_capturing():
            self._fence()
        for layer in layers:
            gather(self, layer, slots, real, counts, sources, targets)
        result.masked_fill_(self.status != 0, -1)
        torch._assert_async(self.status == 0, "DataSystem mapped HiSparse plan failed")

    def drop(self, slot, producer=None, state=None):
        self._check_owner()
        binding = self.active.get(slot)
        if binding is None:
            return False
        if len(self.retired) >= self.retire_limit:
            self.poll(make_room=True)
        try:
            self._fence(producer)
            self.lengths[slot].zero_()
            self.tables[:, slot].zero_()
            stream = self.stream if self.pool.cuda else producer
            event = stream.record_event() if stream is not None else None
            self.retired.append(_Retired(binding, state, event))
            del self.active[slot]
        except BaseException as exc:
            self.quarantined = True
            raise DrainError("mapped DataSystem retirement fence failed") from exc
        self.retire_peak = max(self.retire_peak, len(self.retired))
        self.poll()
        return True

    def poll(self, *, drain=False, make_room=False):
        self._check_owner()
        try:
            while self.retired:
                item = self.retired[0]
                if item.event is not None and not item.event.query():
                    if not drain and not (
                        make_room and len(self.retired) >= self.retire_limit
                    ):
                        return
                    item.event.synchronize()
                    self.retire_waits += 1
                while item.binding.leases:
                    item.binding.leases[-1].close()
                    item.binding.leases.pop()
                if item.state is not None:
                    item.state.close()
                self.retired.popleft()
                self.retire_count += 1
        except BaseException as exc:
            self.quarantined = True
            raise DrainError("mapped DataSystem request failed to drain") from exc

    def stats(self):
        held = [*self.active.values(), *(r.binding for r in self.retired)]
        return dict(
            self.pool.stats(),
            mapped_pages=self.mapped_pages,
            copied_tail_rows=self.tail_rows,
            active_requests=len(self.active),
            retiring_requests=len(self.retired),
            retired_requests=self.retire_count,
            peak_retiring_requests=self.retire_peak,
            retire_waits=self.retire_waits,
            device_table_bytes=self.tables.nbytes
            + self.lengths.nbytes
            + sum(b.table.nbytes for b in held),
            device_tail_bytes=sum(
                b.tail.nbytes for b in held if b.tail is not None
            ),
        )
