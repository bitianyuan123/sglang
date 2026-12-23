"""Exercise the CUDA residency kernel with the R9 SDK and an isolated mmap fixture."""

import os
from types import SimpleNamespace
from unittest import skipUnless

import torch


@skipUnless(
    os.getenv("HISPARSE_TEST_DEVICE") == "cuda" and torch.cuda.is_available(),
    "set HISPARSE_TEST_DEVICE=cuda on a CUDA host",
)
def test_mapped_indexer_replay_after_request_slot_reuse():
    from hisparse_onload.indexer_queue import IndexerQueue
    from hisparse_onload.testing import load_test_sdk
    from onload_tests.test_read_segments import PoolKV

    from sglang.kernels.ops.kvcache.hisparse import load_cache_to_device_buffer_mla
    from sglang.srt.managers.hisparse_mapped import MappedDSAReader

    client = PoolKV()
    store = load_test_sdk().HiSparseStore(client, 1 << 20)
    src = torch.empty((1, 2), device="cuda", dtype=torch.int64)
    dst = torch.empty_like(src, dtype=torch.int32)
    counts = torch.zeros(1, device="cuda", dtype=torch.int32)
    slots = torch.zeros(1, device="cuda", dtype=torch.int64)
    real = torch.ones_like(counts)
    selected = torch.tensor([[4, 5]], dtype=torch.int32, device="cuda")
    initial = selected.new_tensor([[0, 1, 2, 3, -1]])
    tokens = torch.empty_like(initial)
    locations = selected.new_tensor([[9, 7, 3, 5, 11]])
    seq = counts.new_tensor([9])
    order = torch.arange(4, dtype=torch.int16, device="cuda").view(1, -1)
    lru = torch.empty_like(order)
    logical = torch.arange(16, device="cuda").view(1, -1)
    hot = torch.empty((16, 1, 8), device="cuda", dtype=torch.float32)
    dummy = torch.zeros(hot.shape, dtype=hot.dtype, pin_memory=True)
    output = torch.empty_like(selected)
    reader = MappedDSAReader(
        SimpleNamespace(
            item_size_bytes=32,
            page_size=4,
            top_k=2,
            kv_layers={0: hot},
            transfer=SimpleNamespace(),
            store=store,
            device="cuda",
            req_to_host_pool=logical,
            _miss_src=src,
        ),
        1 << 18,
    )

    def plan():
        tokens.copy_(initial)
        lru.copy_(order)
        counts.zero_()
        load_cache_to_device_buffer_mla(
            top_k_tokens=selected,
            device_buffer_tokens=tokens,
            host_cache_locs=logical,
            device_buffer_locs=locations,
            host_cache=dummy,
            device_buffer=hot,
            top_k_device_locs=output,
            req_pool_indices=slots,
            seq_lens=seq,
            lru_slots=lru,
            item_size_bytes=32,
            num_top_k=2,
            hot_buffer_size=4,
            block_size=256,
            num_real_reqs=real,
            miss_src=src,
            miss_dst=dst,
            miss_count=counts,
            skip_io=True,
        )

    def run():
        plan()
        reader.consume((0,), slots, real, counts, src, dst, output)

    queue = IndexerQueue("cuda", 1, 2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for generation in range(2):
            scope = store.private_request()
            source = torch.arange(64, dtype=hot.dtype).view(8, 1, 8) + generation * 1000
            state = SimpleNamespace(length=8, pages={})
            for page, rows in enumerate(source.chunk(2)):
                ref = scope.put(f"page-{page}", rows.view(torch.uint8).flatten().numpy())
                client.map_page(ref, name=generation, offset=page * 128)
                state.pages[0, page] = (scope, ref)
            reader.admit(0, state, range(8), {0: hot})
            try:
                reader.before_forward()
                if generation == 0:
                    run()
                    pairs = queue.export(src, dst, counts, slots=slots)
                    assert sorted(pairs) == [
                        (0, 4 + i, p) for i, p in enumerate(output[0].tolist())
                    ]
                    real.zero_()
                    run()
                    assert output.tolist() == [[-1, -1]]
                    stream.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        run()
                    real.fill_(1)
                else:
                    selected.copy_(selected.new_tensor([[3, 7]]))
                    # Row 3 is a hit. Seed its resident slot before replay.
                    hot[5].copy_(source[3])
                graph.replay()
                stream.synchronize()
                torch.testing.assert_close(
                    hot[output[0].long()].cpu(), source[selected[0].long().cpu()]
                )
                assert counts.item() == 2 - generation
            finally:
                reader.drop(0, stream, scope)
        reader.poll(drain=True)
        assert reader.stats()["mapped_history_leases"] == 0
        assert store.window_used == 0
