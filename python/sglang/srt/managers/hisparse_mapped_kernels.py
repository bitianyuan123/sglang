"""Consume the CUDA RecordMissPlan outputs without exporting the top-k to the CPU."""

import triton
import triton.language as tl


@triton.jit
def _resolve(
    slots,
    real,
    counts,
    sources,
    targets,
    lengths,
    tables,
    addresses,
    owners,
    status,
    n,
    max_slots,
    capacity,
    K: tl.constexpr,
    PAGE: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = pos // K
    actual = tl.load(real)
    live = (pos < n) & (row < actual)
    count = tl.load(counts + row, live, 0)
    active = live & (pos % K < count) & (count <= K)
    slot = tl.load(slots + row, active, -1).to(tl.int64)
    source = tl.load(sources + pos, active, -1)
    target = tl.load(targets + pos, active, -1).to(tl.int64)
    bound = active & (slot >= 0) & (slot < max_slots)
    length = tl.load(lengths + slot, bound, 0)
    base = tl.load(tables + slot, bound, 0)
    valid = bound & (source >= 0) & (source < length) & (base != 0)
    table = base.to(tl.pointer_type(tl.int64))
    page = tl.load(table + source // PAGE, valid, 0)
    address = page + (source % PAGE) * WIDTH
    writable = (target >= 0) & (target < capacity)
    good = valid & (page != 0) & writable
    previous = tl.atomic_xchg(owners + target, 1, good, sem="relaxed")
    error = tl.where((count < 0) | (count > K), 1, 0)
    error |= tl.where((actual < 0) | (actual > n // K), 2, 0)
    error |= tl.where(active, tl.where(good, 0, 4), 0)
    error |= tl.where(good & (previous != 0), 8, 0)
    tl.atomic_or(status + 0 * pos, error, error != 0, sem="relaxed")
    tl.store(addresses + pos, address, good)


@triton.jit
def _gather(
    real,
    counts,
    targets,
    addresses,
    owners,
    status,
    output,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    GROUP: tl.constexpr,
):
    batch = tl.program_id(1)
    if (batch >= tl.load(real)) | (tl.load(status) != 0):
        return
    start = tl.program_id(0) * GROUP
    count = tl.load(counts + batch)
    for i in tl.static_range(GROUP):
        col = start + i
        if col < count:
            pos = batch * K + col
            target = tl.load(targets + pos).to(tl.int64)
            address = tl.load(addresses + pos).to(tl.pointer_type(tl.uint8))
            offset = tl.arange(0, TILE)
            value = tl.load(address + offset, offset < WIDTH, 0)
            tl.store(output + target * WIDTH + offset, value, offset < WIDTH)
            tl.store(owners + target, 0)


def gather(reader, layer, slots, real, counts, sources, targets):
    batch, k = sources.shape
    width = reader.width
    out = reader.buffers[layer]
    n = batch * k
    _resolve[(triton.cdiv(n, 128),)](
        slots,
        real,
        counts,
        sources,
        targets,
        reader.lengths,
        reader.tables[reader.layers[layer]],
        reader.addresses,
        reader.owners,
        reader.status,
        n,
        reader.lengths.numel(),
        out.numel() // width,
        k,
        reader.page_size,
        width,
        128,
    )
    group = min(8, triton.next_power_of_2(max(1, n // 4096)))
    _gather[(triton.cdiv(k, group), batch)](
        real,
        counts,
        targets,
        reader.addresses,
        reader.owners,
        reader.status,
        out,
        k,
        width,
        triton.next_power_of_2(width),
        group,
    )
