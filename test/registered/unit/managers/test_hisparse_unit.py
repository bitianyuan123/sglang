"""Unit tests for HiSparse hierarchical sparse KV cache system.

Tests cover:
- CUDA kernel correctness (swap_in_selected_pages vs naive_load_topk oracle)
- Memory allocator lifecycle (alloc / free / available_size)
- Request lifecycle (staging path, direct-to-host path)
- Batch multi-request correctness
"""

import json
import os
import secrets
import unittest
from array import array
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import (
    get_device,
    get_device_module,
    is_cuda,
    is_hip,
    is_xpu,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.scheduler_test_utils import FakeReq, leaving_retirer

register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")
register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

DEVICE = get_device()


# ---------------------------------------------------------------------------
# Test configuration (small-scale for fast CI runs)
# ---------------------------------------------------------------------------
SIZE = 2048  # device buffer pool size (tokens)
PAGE_SIZE = 64  # page size (must be 64 for CUDA, 1 for ROCm)
TOP_K = 256  # top-k selection count
DEVICE_BUFFER_SIZE = 512  # device buffer per request
HOST_TO_DEVICE_RATIO = 2
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
KV_CACHE_DIM = 576  # MLA dim (DeepSeek-style)
LAYER_NUM = 2
MAX_NUM_REQS = 8
MAX_CONTEXT_LEN = 2048


def _make_req(rid="test-req-0", origin_input_ids=None, output_ids=None):
    """Create a minimal mock Req object with the fields HiSparseCoordinator uses."""
    if origin_input_ids is None:
        origin_input_ids = list(range(64))
    if output_ids is None:
        output_ids = []
    req = FakeReq(
        rid=rid,
        origin_input_ids=origin_input_ids,
        output_ids=output_ids,
        fill_ids=origin_input_ids + output_ids,
        seqlen=len(origin_input_ids) + len(output_ids),
        kv=ReqKvInfo(),
        finished_reason=None,
        hisparse_staging=False,
        staging=False,
    )
    req.finished = lambda: req.finished_reason is not None
    return req


def naive_load_topk(
    coordinator,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    top_k_tokens: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    """Per-request reference for swap_in_selected_pages (non-dsv4 path): load the
    selected tokens of each request into device memory and return their device
    indices, shape (num_reqs, top_k)."""
    assert not coordinator.is_dsv4_hisparse, (
        "naive_load_topk is not implemented for dsv4 hisparse"
    )
    num_reqs = req_pool_indices.size(0)
    top_k_indices = torch.full(
        (num_reqs, coordinator.top_k), -1, dtype=torch.int32, device=coordinator.device
    )

    for i in range(num_reqs):
        seq_len = int(seq_lens[i].item())
        top_n = min(seq_len, coordinator.top_k)
        if top_n == 0:
            continue

        req_idx = int(req_pool_indices[i].item())
        selected_tokens = top_k_tokens[i, :top_n].to(dtype=torch.int64)

        assert torch.all(selected_tokens >= 0), (
            f"Req {req_idx}: selected tokens contain negative positions"
        )
        assert torch.all(selected_tokens < seq_len), (
            f"Req {req_idx}: selected tokens {selected_tokens.tolist()} "
            f"out of range for seq_len={seq_len}"
        )

        if seq_len <= coordinator.device_buffer_size:
            device_indices = coordinator.req_to_device_buffer[req_idx, selected_tokens]
        else:
            device_indices = torch.empty(
                top_n, dtype=torch.int64, device=coordinator.device
            )

            is_latest_token = selected_tokens == (seq_len - 1)
            needs_host_load = ~is_latest_token

            device_indices[is_latest_token] = coordinator.req_to_device_buffer[
                req_idx, coordinator.device_buffer_size
            ]

            num_to_load = int(needs_host_load.sum().item())
            if num_to_load > 0:
                tokens_to_load = selected_tokens[needs_host_load]
                host_locs = coordinator.req_to_host_pool[req_idx, tokens_to_load]

                invalid_mask = host_locs < 0
                if torch.any(invalid_mask):
                    bad_positions = tokens_to_load[invalid_mask].tolist()
                    raise AssertionError(
                        f"Req {req_idx} (seq_len={seq_len}, layer={layer_id}): "
                        f"missing host backup at token positions {bad_positions}"
                    )

                buffer_locs = coordinator.req_to_device_buffer[req_idx, :num_to_load]
                device_indices[needs_host_load] = buffer_locs

                coordinator.mem_pool_host.load_to_device_per_layer(
                    coordinator.mem_pool_device,
                    host_locs,
                    buffer_locs,
                    layer_id,
                    io_backend="kernel",
                )

        top_k_indices[i, :top_n] = device_indices.to(torch.int32)

    return top_k_indices


class TestHiSparseUnit(unittest.TestCase):
    """Test class that builds a minimal HiSparse component stack."""

    # ==================================================================
    # Fixture
    # ==================================================================

    @classmethod
    def setUpClass(cls):
        if not (is_cuda() or is_hip() or is_xpu()):
            raise unittest.SkipTest("CUDA/ROCm/XPU not available.")

        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29599")
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="gloo", rank=0, world_size=1)
        cls.tp_group = torch.distributed.group.WORLD

        from sglang.srt.mem_cache.pool_host.common import (
            ALLOC_MEMORY_FUNCS,
            alloc_with_pin_memory,
        )

        cls._original_alloc = ALLOC_MEMORY_FUNCS[DEVICE]
        ALLOC_MEMORY_FUNCS[DEVICE] = alloc_with_pin_memory

        if is_hip():
            from sglang.srt.layers.attention.dsa.utils import (
                aiter_can_use_preshuffle_paged_mqa,
            )

            global_page_size = 64 if aiter_can_use_preshuffle_paged_mqa() else 1
        else:
            global_page_size = PAGE_SIZE

        from sglang.srt.mem_cache.allocator.hisparse import (
            HiSparseTokenToKVPoolAllocator,
        )
        from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool

        cls.device_pool = HiSparseDSATokenToKVPool(
            size=SIZE,
            page_size=global_page_size,
            kv_lora_rank=KV_LORA_RANK,
            dtype=torch.bfloat16,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            layer_num=LAYER_NUM,
            device=DEVICE,
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=KV_CACHE_DIM,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        cls.allocator = HiSparseTokenToKVPoolAllocator(
            size=SIZE,
            page_size=global_page_size,
            dtype=torch.bfloat16,
            device=DEVICE,
            kvcache=cls.device_pool,
            need_sort=False,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )

        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        cls.req_to_token_pool = ReqToTokenPool(
            size=MAX_NUM_REQS,
            row_width=MAX_CONTEXT_LEN,
            device=DEVICE,
            enable_memory_saver=False,
        )

        from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator

        cls.page_size = global_page_size
        cls.coordinator = HiSparseCoordinator(
            req_to_token_pool=cls.req_to_token_pool,
            token_to_kv_pool_allocator=cls.allocator,
            top_k=TOP_K,
            device_buffer_size=DEVICE_BUFFER_SIZE,
            device=DEVICE,
            tp_group=cls.tp_group,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )

    @classmethod
    def tearDownClass(cls):
        from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS

        ALLOC_MEMORY_FUNCS[DEVICE] = cls._original_alloc
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def setUp(self):
        """Reset shared allocator / coordinator state so tests are isolated.

        Without this, a mid-test assertion failure skips cleanup and leaks
        resources, causing unrelated failures in later tests.

        The code under test reads its configuration from the bags -- the PD
        decode prealloc path asks whether the decode radix cache is on -- so a
        case here needs a published config, the way a real process has one.
        """
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="scheduler")
        self.allocator.clear()
        self.req_to_token_pool.clear()
        self.coordinator.mem_pool_host.clear()
        # Reset per-request coordinator bookkeeping
        self.coordinator.req_to_device_buffer.zero_()
        self.coordinator.req_device_buffer_size.zero_()
        self.coordinator.req_to_host_pool.fill_(-1)
        self.coordinator.req_to_host_pool_allocated_len.zero_()
        self.coordinator.req_device_buffer_tokens.fill_(-1)
        self.coordinator.req_device_buffer_token_locs.fill_(-1)
        self.coordinator.lru_slots[:] = self.coordinator._lru_init.view(1, 1, -1)
        # A failed test may leave requests staged; retire them.
        for req in list(self.coordinator.ack_staging_queue):
            leaving_retirer().release(req, checkpoint=False)
        self.coordinator._has_pending_backup = False
        for i in range(len(self.coordinator._skip_first_backup)):
            self.coordinator._skip_first_backup[i] = False

    # ==================================================================
    # Low-level helpers
    # ==================================================================

    def _alloc_req_slot(self, req):
        """Allocate a req_pool_idx for the request."""
        indices = self.req_to_token_pool.alloc([req])
        self.assertIsNotNone(indices, "Failed to allocate req pool slot")
        return req.kv.req_pool_idx

    def _free_req_slot(self, req):
        """Free the req_pool_idx."""
        if req.kv.req_pool_idx is not None:
            self.req_to_token_pool.free(req)

    def _alloc_kv(self, req, fill_len, *, logical_only=False):
        """Allocate KV indices, write req_to_token_pool, update req fields.
        If logical_only=True, uses alloc_logical_only (PD-separated path).
        Returns kv_loc tensor."""
        device = self.allocator.device
        alloc_fn = (
            self.allocator.alloc_logical_only
            if logical_only
            else self.allocator.alloc_extend
        )
        kv_loc = alloc_fn(
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
            prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
            seq_lens=torch.tensor([fill_len], dtype=torch.int64, device=device),
            seq_lens_cpu=torch.tensor([fill_len], dtype=torch.int64),
            last_loc=torch.tensor([-1], dtype=torch.int64, device=device),
            extend_num_tokens=fill_len,
        )
        self.assertIsNotNone(kv_loc, "KV alloc failed")
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(0, len(kv_loc))), kv_loc
        )
        req.kv.kv_allocated_len = fill_len
        req.kv.kv_committed_len = fill_len
        req.full_untruncated_fill_ids = array("q", range(fill_len))
        req.extend_end = fill_len
        return kv_loc

    # ==================================================================
    # Mid-level helpers
    # ==================================================================

    @staticmethod
    def _kv_pattern(layer_id, token_id):
        """Deterministic KV value for (layer, token) — used by write & verify."""
        v = (layer_id * 10000 + token_id + 1) * 0.001
        return float(torch.tensor(v, dtype=torch.bfloat16))

    def _write_device_patterns(self, kv_loc, fill_len):
        """Write distinguishable patterns into device KV buffer for all layers.

        kv_loc contains *logical* indices; we must translate them to hisparse
        device indices before indexing kv_buffer (which is sized for the
        hisparse pool, not the larger logical space).
        """
        hisparse_locs = self.allocator.full_to_hisparse_device_index_mapping[kv_loc]
        for lid in range(LAYER_NUM):
            for i in range(fill_len):
                self.device_pool.kv_buffer[lid][hisparse_locs[i]] = self._kv_pattern(
                    lid, i
                )

    def _populate_host_pool(self, req, fill_len):
        """Allocate host slots, write known patterns, register in coordinator.
        Returns host_indices (device tensor)."""
        host_pool = self.coordinator.mem_pool_host
        host_indices = host_pool.alloc(fill_len)
        self.assertIsNotNone(host_indices, "Host alloc failed")
        host_indices = host_indices.to(device=DEVICE)
        self.coordinator.req_to_host_pool[req.kv.req_pool_idx, :fill_len] = host_indices
        self.coordinator.req_to_host_pool_allocated_len[req.kv.req_pool_idx] = fill_len
        for lid in range(LAYER_NUM):
            for i in range(fill_len):
                host_pool.kv_buffer[lid][host_indices[i]] = self._kv_pattern(lid, i)
        return host_indices

    def _build_topk_tokens(self, fill_len, *, include_newest=False):
        """Build a 1-D [TOP_K] int32 device tensor of token positions.

        If include_newest=True, fill_len-1 is guaranteed as the last valid slot.
        Pads with -1 when fill_len (or fill_len-1) < TOP_K.

        For long-sequence tests (fill_len > DEVICE_BUFFER_SIZE) where the
        "newest token" reserved slot is not populated (it requires an actual
        decode step + map_last_loc_to_buffer), callers should pass
        ``fill_len - 1`` as the effective pool size so position fill_len-1 is
        never randomly selected.
        """
        n = min(fill_len, TOP_K)
        if include_newest and n > 1:
            tokens = torch.randperm(fill_len - 1, device=DEVICE)[: n - 1].to(
                torch.int32
            )
            tokens = torch.cat(
                [tokens, torch.tensor([fill_len - 1], dtype=torch.int32, device=DEVICE)]
            )
        else:
            tokens = torch.randperm(fill_len, device=DEVICE)[:n].to(torch.int32)
        if n < TOP_K:
            pad = torch.full((TOP_K - n,), -1, dtype=torch.int32, device=DEVICE)
            tokens = torch.cat([tokens, pad])
        return tokens

    def _make_batch_tensors(self, reqs, fill_lens):
        """Build (req_pool_indices [int64], seq_lens [int32]) on the active device."""
        rpi = torch.tensor(
            [r.kv.req_pool_idx for r in reqs], dtype=torch.int64, device=DEVICE
        )
        sls = torch.tensor(fill_lens, dtype=torch.int32, device=DEVICE)
        return rpi, sls

    def _assert_kv_correct(self, locs_row, tokens_row, layer_id, count, msg=""):
        """Assert device KV data at *locs_row[:count]* matches the written
        pattern for the corresponding *tokens_row[:count]* positions."""
        for i in range(count):
            tok = int(tokens_row[i].item())
            if tok < 0:
                continue
            expected = self._kv_pattern(layer_id, tok)
            actual = self.device_pool.kv_buffer[layer_id][locs_row[i].long()]
            self.assertTrue(
                torch.allclose(
                    actual.float(),
                    torch.full_like(actual.float(), expected),
                    atol=1e-2,
                ),
                f"{msg}layer {layer_id}, token {tok}: KV data mismatch",
            )

    def _assert_matches_naive(self, rpi, sls, batch, kernel_locs, layer_id, msg=""):
        """Assert kernel swap_in KV data matches naive_load_topk KV data."""
        naive_locs = naive_load_topk(self.coordinator, rpi, sls, batch, layer_id)
        for b in range(batch.shape[0]):
            for i in range(TOP_K):
                if batch[b, i] < 0:
                    continue
                naive_data = self.device_pool.kv_buffer[layer_id][
                    naive_locs[b, i].long()
                ]
                kernel_data = self.device_pool.kv_buffer[layer_id][
                    kernel_locs[b, i].long()
                ]
                self.assertTrue(
                    torch.allclose(naive_data.float(), kernel_data.float(), atol=1e-2),
                    f"{msg}layer {layer_id}, b{b} idx {i}: naive != kernel",
                )

    def _swap_in_selected_pages(
        self,
        rpi: torch.Tensor,
        sls: torch.Tensor,
        batch: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Wrapper that sets num_real_reqs before calling swap_in_selected_pages.

        In production, model_runner sets num_real_reqs before each forward
        pass.  Tests must replicate that to get correct kernel behaviour.
        """
        self.coordinator.num_real_reqs[0] = rpi.shape[0]
        return self.coordinator.swap_in_selected_pages(rpi, sls, batch, layer_id)

    def _cleanup_req(self, req, kv_loc, *, logical_only=False):
        """release_request -> free KV -> free req slot."""
        self.coordinator.release_request(req)
        if logical_only:
            self.allocator.logical_attn_allocator.free(kv_loc)
        else:
            self.allocator.free(kv_loc)
        self._free_req_slot(req)

    def _get_initial_sizes(self):
        """Snapshot allocator available sizes."""
        return (
            self.allocator.logical_attn_allocator.available_size(),
            self.allocator.hisparse_attn_allocator.available_size(),
            self.coordinator.mem_pool_host.available_size(),
        )

    def _assert_sizes_restored(self, initial_sizes, msg=""):
        """Assert allocator sizes match the snapshot."""
        logical, hisparse, host = self._get_initial_sizes()
        self.assertEqual(logical, initial_sizes[0], f"Logical leak {msg}")
        self.assertEqual(hisparse, initial_sizes[1], f"HiSparse leak {msg}")
        self.assertEqual(host, initial_sizes[2], f"Host leak {msg}")

    # ==================================================================
    # Test: Kernel correctness — short sequence (fast path)
    # ==================================================================
    def test_kernel_correctness_short_seq(self):
        """Short seq (len <= device_buffer_size): kernel fast path returns
        device buffer locs, matching naive_load_topk."""
        initial = self._get_initial_sizes()
        req = _make_req("short-seq", list(range(self.page_size)))
        self._alloc_req_slot(req)

        fill_len = self.page_size
        kv_loc = self._alloc_kv(req, fill_len)
        self._write_device_patterns(kv_loc, fill_len)
        self.coordinator.alloc_device_buffer(req)

        tokens = self._build_topk_tokens(fill_len)
        batch = tokens.unsqueeze(0)
        rpi, sls = self._make_batch_tensors([req], [fill_len])

        for lid in range(LAYER_NUM):
            naive_locs = naive_load_topk(self.coordinator, rpi, sls, batch, lid)
            kernel_locs = self._swap_in_selected_pages(rpi, sls, batch, lid)
            valid = batch[0] >= 0
            self.assertTrue(
                torch.equal(naive_locs[0][valid].cpu(), kernel_locs[0][valid].cpu()),
                f"Layer {lid}: kernel locs != naive oracle",
            )

        self._cleanup_req(req, kv_loc)
        self._assert_sizes_restored(initial, "short_seq")

    # ==================================================================
    # Test: Kernel correctness — long sequence (cache miss + host DMA)
    # ==================================================================
    def test_kernel_correctness_long_seq(self):
        """Long seq (len > device_buffer_size): kernel loads from host,
        matching naive_load_topk for data correctness."""
        initial = self._get_initial_sizes()
        fill_len = DEVICE_BUFFER_SIZE + self.page_size * 2
        req = _make_req("long-seq", list(range(fill_len)))
        self._alloc_req_slot(req)

        kv_loc = self._alloc_kv(req, fill_len, logical_only=True)
        self._populate_host_pool(req, fill_len)
        self.coordinator.admit_request_direct(req)

        # Pass fill_len-1 so position fill_len-1 ("newest token") is never
        # randomly selected — its reserved device-buffer slot is only valid
        # after map_last_loc_to_buffer in a real decode step.
        tokens = self._build_topk_tokens(fill_len - 1)
        batch = tokens.unsqueeze(0)
        rpi, sls = self._make_batch_tensors([req], [fill_len])

        for lid in range(LAYER_NUM):
            naive_locs = naive_load_topk(self.coordinator, rpi, sls, batch, lid)
            kernel_locs = self._swap_in_selected_pages(rpi, sls, batch, lid)
            self.assertTrue(torch.all(naive_locs[0, :TOP_K] >= 0))
            self.assertTrue(torch.all(kernel_locs[0, :TOP_K] >= 0))
            # Verify both return correct KV data independently
            self._assert_kv_correct(naive_locs[0], tokens, lid, TOP_K, msg="Naive: ")
            self._assert_kv_correct(kernel_locs[0], tokens, lid, TOP_K, msg="Kernel: ")

        self._cleanup_req(req, kv_loc, logical_only=True)
        self._assert_sizes_restored(initial, "long_seq")

    @unittest.skipUnless(is_cuda(), "CUDA RecordMissPlan + SkipIO")
    def test_plan_only_mixed_hot_and_cold_rows(self):
        c = self.coordinator
        length = DEVICE_BUFFER_SIZE + self.page_size * 2
        req = _make_req("mixed-plan", list(range(length)))
        self._alloc_req_slot(req)
        logical = self._alloc_kv(req, length, logical_only=True)
        self._populate_host_pool(req, length)
        c.admit_request_direct(req)
        try:
            slots, lengths = self._make_batch_tensors([req], [length])
            selected = torch.arange(TOP_K, dtype=torch.int32, device=DEVICE)[None]
            c.num_real_reqs.fill_(1)
            c.swap_in_selected_pages(slots, lengths, selected, 0)
            cold = TOP_K
            selected[0, 0] = cold
            device_bytes = self.device_pool.kv_buffer[0].view(torch.uint8)
            before = device_bytes.clone()
            with (
                unittest.mock.patch.object(c, "plan_only", True),
                unittest.mock.patch.object(
                    c,
                    "_miss_src",
                    torch.empty_like(selected, dtype=torch.int64),
                    create=True,
                ),
                unittest.mock.patch.object(
                    c, "_miss_dst", torch.empty_like(selected), create=True
                ),
                unittest.mock.patch.object(
                    c, "_miss_count", torch.zeros_like(lengths), create=True
                ),
            ):
                found = c._run_swap_in_kernel(
                    slots, lengths, selected, 0, record_plan=True
                )
                self.assertEqual(c._miss_count[0].item(), 1)
                self.assertEqual(
                    c._miss_src[0, 0].item(),
                    c.req_to_host_pool[req.kv.req_pool_idx, cold].item(),
                )
                self.assertEqual(c._miss_dst[0, 0].item(), found[0, 0].item())
                self.assertTrue(torch.equal(before, device_bytes))
        finally:
            self._cleanup_req(req, logical, logical_only=True)

    # ==================================================================
    # Test: Kernel LRU replacement across multiple decode steps
    # ==================================================================
    def test_kernel_lru_replacement(self):
        """Multi-step swap-in: second call hits cached tokens, only
        evicts/loads new misses."""
        initial = self._get_initial_sizes()
        fill_len = DEVICE_BUFFER_SIZE + self.page_size * 2
        req = _make_req("lru-test", list(range(fill_len)))
        self._alloc_req_slot(req)

        kv_loc = self._alloc_kv(req, fill_len, logical_only=True)
        self._populate_host_pool(req, fill_len)
        self.coordinator.admit_request_direct(req)

        rpi, sls = self._make_batch_tensors([req], [fill_len])

        # Step 1: load the first TOP_K positions from host (no newest token —
        # the reserved slot is only valid after map_last_loc_to_buffer which is
        # called during an actual decode step, not modelled here).
        tokens_s1 = torch.arange(TOP_K, dtype=torch.int32, device=DEVICE)
        locs1 = self._swap_in_selected_pages(
            rpi, sls, tokens_s1.unsqueeze(0), layer_id=0
        )
        self.assertTrue(torch.all(locs1[0, :TOP_K] >= 0))

        # Step 2: half overlap (hit) + half new (miss).
        # Choose new tokens from a range safely below fill_len.
        half = TOP_K // 2
        new_start = TOP_K  # first position not in step-1
        tokens_s2 = torch.cat(
            [
                tokens_s1[:half],  # hits
                torch.arange(
                    new_start, new_start + half, dtype=torch.int32, device=DEVICE
                ),  # misses
            ]
        )
        locs2 = self._swap_in_selected_pages(
            rpi, sls, tokens_s2.unsqueeze(0), layer_id=0
        )
        self.assertTrue(torch.all(locs2[0, :TOP_K] >= 0))

        # Verify repeated (hit) tokens still have correct KV data
        self._assert_kv_correct(
            locs2[0], tokens_s2, layer_id=0, count=half, msg="LRU hit: "
        )
        # Also verify new (miss) tokens loaded correctly
        self._assert_kv_correct(
            locs2[0, half:],
            tokens_s2[half:],
            layer_id=0,
            count=half,
            msg="LRU miss: ",
        )

        self._cleanup_req(req, kv_loc, logical_only=True)
        self._assert_sizes_restored(initial, "lru_replacement")

    # ==================================================================
    # Test: Allocator alloc/free lifecycle
    # ==================================================================
    def test_allocator_alloc_free_cycle(self):
        """alloc_extend / alloc_device_buffer / free restores available_size."""
        initial = self._get_initial_sizes()
        device = self.allocator.device
        fill_len = self.page_size * 2

        kv_loc = self.allocator.alloc_extend(
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
            prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
            seq_lens=torch.tensor([fill_len], dtype=torch.int64, device=device),
            seq_lens_cpu=torch.tensor([fill_len], dtype=torch.int64),
            last_loc=torch.tensor([-1], dtype=torch.int64, device=device),
            extend_num_tokens=fill_len,
        )
        self.assertIsNotNone(kv_loc)
        self.assertEqual(len(kv_loc), fill_len)

        mapping = self.allocator.full_to_hisparse_device_index_mapping[kv_loc]
        self.assertTrue(torch.all(mapping > 0), "Mapping should be non-zero")
        self.assertLess(self.allocator.available_size(), initial[0])

        need_size = min(
            ((fill_len + self.page_size - 1) // self.page_size) * self.page_size,
            DEVICE_BUFFER_SIZE,
        )
        buf_idx = self.allocator.alloc_device_buffer(kv_loc, need_size)
        self.assertIsNotNone(buf_idx)
        mapping_after = self.allocator.full_to_hisparse_device_index_mapping[kv_loc]
        self.assertTrue(torch.all(mapping_after == 0), "Mapping should be cleared")

        self.allocator.free_hisparse_indices(buf_idx)
        self.allocator.logical_attn_allocator.free(kv_loc)
        self._assert_sizes_restored(initial, "alloc_free_cycle")

    def test_allocator_page_size_one_alloc_free_cycle(self):
        """alloc() maps logical to hisparse indices for ROCm page_size=1."""
        if self.page_size != 1:
            self.skipTest("page_size=1 alloc path is ROCm-specific")

        initial = self._get_initial_sizes()
        need_size = 16

        kv_loc = self.allocator.alloc(need_size)
        self.assertIsNotNone(kv_loc)
        self.assertEqual(len(kv_loc), need_size)

        mapping = self.allocator.full_to_hisparse_device_index_mapping[kv_loc]
        self.assertTrue(torch.all(mapping > 0), "Mapping should be non-zero")
        self.assertLess(self.allocator.available_size(), initial[0])

        self.allocator.free(kv_loc)
        mapping_after = self.allocator.full_to_hisparse_device_index_mapping[kv_loc]
        self.assertTrue(torch.all(mapping_after == 0), "Mapping should be cleared")
        self._assert_sizes_restored(initial, "page_size_one_alloc_free_cycle")

    def test_decode_remap_frees_stale_page_size_one_mapping(self):
        """map_last_loc_to_buffer frees the temporary alloc() hisparse slot."""
        if self.page_size != 1:
            self.skipTest("page_size=1 decode remap path is ROCm-specific")

        initial = self._get_initial_sizes()
        device = self.allocator.device
        fill_len = 2
        req = _make_req("decode-remap", list(range(fill_len)))
        self._alloc_req_slot(req)

        kv_loc = self._alloc_kv(req, fill_len)
        self.coordinator.alloc_device_buffer(req)
        self.coordinator._skip_first_backup[req.kv.req_pool_idx] = True

        out_loc = self.allocator.alloc(1)
        self.assertIsNotNone(out_loc)
        stale_loc = self.allocator.full_to_hisparse_device_index_mapping[
            out_loc
        ].clone()
        self.assertTrue(torch.all(stale_loc > 0), "Temporary mapping should exist")

        seq_len = fill_len + 1
        self.req_to_token_pool.write((req.kv.req_pool_idx, fill_len), out_loc)
        req.kv.kv_allocated_len = seq_len
        req.kv.kv_committed_len = seq_len

        self.coordinator.map_last_loc_to_buffer(
            seq_lens=torch.tensor([seq_len], dtype=torch.int64, device=device),
            out_cache_loc=out_loc,
            req_pool_indices=torch.tensor(
                [req.kv.req_pool_idx], dtype=torch.int64, device=device
            ),
            seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int64),
            req_pool_indices_cpu=torch.tensor([req.kv.req_pool_idx], dtype=torch.int64),
        )

        remapped_loc = self.allocator.full_to_hisparse_device_index_mapping[out_loc]
        self.assertTrue(torch.all(remapped_loc > 0), "Remapped loc should exist")
        self.assertFalse(
            torch.equal(stale_loc, remapped_loc),
            "Decode loc should move from temporary mapping to device buffer",
        )
        self.assertEqual(
            self.allocator.hisparse_attn_allocator.available_size(),
            initial[1] - seq_len,
        )

        self.coordinator.release_request(req)
        self.allocator.logical_attn_allocator.free(torch.cat([kv_loc, out_loc]))
        self._free_req_slot(req)
        self._assert_sizes_restored(initial, "decode_remap")

    # ==================================================================
    # Test: Staging (PD Colocate) path
    # ==================================================================
    def _datasystem_coordinator(self, secret=None):
        from sglang.srt.managers.hisparse_datasystem import DataSystemCoordinator

        options = json.loads(os.environ["SGLANG_TEST_HISPARSE_DATASYSTEM"])
        options.setdefault("compatibility_id", "sglang-test-synthetic-bf16-v1")
        options.setdefault("ingress_tokens", self.page_size)
        if secret is not None:
            options["pd_handoff_secret_env"] = "SGLANG_TEST_HANDOFF_KEY"
            env = unittest.mock.patch.dict(os.environ, SGLANG_TEST_HANDOFF_KEY=secret)
            env.start()
            self.addCleanup(env.stop)
        coordinator = DataSystemCoordinator(
            datasystem=options,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator,
            top_k=TOP_K,
            device_buffer_size=DEVICE_BUFFER_SIZE,
            device=DEVICE,
            tp_group=self.tp_group,
            num_draft_tokens=0,
        )
        self.addCleanup(coordinator.destroy)
        return coordinator

    @staticmethod
    def _datasystem_req(name, length):
        req = _make_req(name, list(range(length)))
        req.input_embeds = req.positional_embed_overrides = None
        req.multimodal_inputs = None
        req.cache_salt = req.extra_key = req.session = req.lora_id = None
        req.bootstrap_host = req.bootstrap_port = req.bootstrap_room = None
        req.bidir_prefix_len = -1
        req.skip_radix_cache_insert = False
        req.is_dllm = lambda: False
        req._compute_max_prefix_len = lambda n: n - 1
        req.prefix_len = req.storage_hit_length = 0
        req.extend_end = length
        return req

    def _check_datasystem_dsa_decode(
        self, coordinator, slots, lengths, tokens, reference
    ):
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        backend.dsa_decode_impl = "triton"
        backend.dsa_index_kpool = 1
        backend.hisparse_coordinator = coordinator
        backend.token_to_kv_pool = self.device_pool
        backend._triton_sparse_mla_workspaces = {}
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=16,
            head_dim=KV_CACHE_DIM,
            v_head_dim=KV_LORA_RANK,
            scaling=KV_CACHE_DIM**-0.5,
            is_cross_attention=False,
        )
        batch = SimpleNamespace(req_pool_indices=slots, seq_lens=lengths)
        q = torch.linspace(-0.5, 0.5, layer.tp_q_head_num, device=DEVICE)
        q = q.to(torch.bfloat16).view(1, -1, 1).expand(1, -1, layer.head_dim)
        output = backend.forward_decode(
            q, None, None, layer, batch, save_kv_cache=False, topk_indices=tokens[None]
        )
        rows = reference[tokens.cpu().long()].reshape(-1, layer.head_dim).float()
        scores = (q.cpu().float() @ rows.T) * layer.scaling
        expected = scores.softmax(dim=-1) @ rows[:, : layer.v_head_dim]
        self.assertEqual(output.shape, (1, layer.tp_q_head_num, layer.v_head_dim))
        torch.testing.assert_close(output.float().cpu(), expected, atol=0.003, rtol=0.01)

    @unittest.skipUnless(
        os.environ.get("SGLANG_TEST_HISPARSE_DATASYSTEM"), "requires DataSystem workers"
    )
    def test_datasystem_remote_rows(self):
        config = json.loads(os.environ["SGLANG_TEST_HISPARSE_DATASYSTEM"])
        mode = config.get("rh2d_mode", "staged")
        with unittest.mock.patch.dict(os.environ, HISPARSE_PROFILE="1"):
            coordinator = self._datasystem_coordinator()
        self.coordinator = coordinator
        length = DEVICE_BUFFER_SIZE + 2 * self.page_size + 1

        first = self._datasystem_req("synthetic-a", length)
        first.cache_salt = secrets.token_hex(16)
        self._alloc_req_slot(first)
        logical = self._alloc_kv(first, length)
        reference = torch.randn(
            LAYER_NUM, length, 1, KV_CACHE_DIM,
            generator=torch.Generator().manual_seed(17),
        ).to(torch.bfloat16)
        physical = self.allocator.full_to_hisparse_device_index_mapping[logical]
        for layer in range(LAYER_NUM):
            self.device_pool.kv_buffer[layer][physical] = reference[layer].to(DEVICE)
        for layer, tensor in coordinator.index_layers.items():
            tensor.fill_(layer + 17)

        move([first], KeyedReqList(ListKind.PREFILL_LAUNCHED))
        coordinator.admit_request_into_staging(first)
        get_device_module().synchronize()
        page_keys = coordinator._prefix_keys(first, length)
        manifest = coordinator.store.retain(page_keys[0])
        try:
            expected_owner = os.environ.get("SGLANG_TEST_HISPARSE_OWNER_ID")
            if expected_owner:
                refs = list(manifest.values())
                for ref, (size, workers) in zip(
                    refs, coordinator.store.locations(refs), strict=True
                ):
                    self.assertEqual(size, ref.size)
                    self.assertIn(expected_owner, workers)
        finally:
            manifest.release()
        coordinator.move_ready_reqs(KeyedReqList(ListKind.DECODING))
        self.assertFalse(first.hisparse_staging)
        self.assertEqual(
            coordinator.mem_pool_host.available_size(), coordinator.ingress_token_limit
        )
        top = torch.arange(
            length - 1 - TOP_K, length - 1, device=DEVICE, dtype=torch.int32
        )
        slots, lengths = self._make_batch_tensors([first], [length])
        coordinator.num_real_reqs.fill_(1)
        for layer in range(LAYER_NUM):
            dst = coordinator.swap_in_selected_pages(slots, lengths, top[None], layer)
            actual = self.device_pool.kv_buffer[layer][dst[0, :TOP_K].long()]
            self.assertTrue(
                torch.equal(actual.cpu(), reference[layer, top.cpu().long()])
            )
        # All selected rows now reside in Hot. One change must fetch only that row.
        resident = set(
            coordinator.req_device_buffer_tokens[
                0, first.kv.req_pool_idx, :DEVICE_BUFFER_SIZE
            ].tolist()
        )
        cold = next(pos for pos in range(length - 1) if pos not in resident)
        before = coordinator.transfer.stats()
        coordinator.swap_in_selected_pages(slots, lengths, top[None], 0)
        self.assertEqual(coordinator.transfer.stats(), before)
        mixed = top.clone()
        mixed[0] = cold
        self._check_datasystem_dsa_decode(
            coordinator, slots, lengths, mixed, reference[0]
        )
        self.assertEqual(coordinator._miss_count[0].item(), 1)
        delta = Counter(coordinator.transfer.stats())
        delta.subtract(before)
        self.assertEqual(delta["read_pages"], 1)
        self.assertEqual(delta["read_selected_bytes"], coordinator.item_size_bytes)
        direct = delta["read_rh2d_pages"]
        staged = sum(
            delta[f"read_{path}_pages"] for path in ("staging", "mapped", "host")
        )
        self.assertEqual(direct + staged, 1)
        if mode == "required":
            self.assertEqual(direct, 1)
        elif mode == "staged":
            self.assertEqual(staged, 1)
        if getattr(coordinator.transfer, "rh2d_mode", "staged") == "auto":
            self.assertEqual(delta["read_rh2d_fallback_pages"], staged)
        dst = coordinator.top_k_device_locs_buffer[0, :TOP_K].long()
        actual = self.device_pool.kv_buffer[0][dst]
        self.assertTrue(torch.equal(actual.cpu(), reference[0, mixed.cpu().long()]))
        self._cleanup_req(first, logical)

        second = self._datasystem_req("synthetic-b", length)
        second.cache_salt = first.cache_salt
        for tensor in coordinator.index_layers.values():
            tensor.zero_()
        imported = coordinator.restore_prefill_prefixes(SimpleNamespace(reqs=[second]))[
            second.rid
        ]
        self.addCleanup(self.allocator.free, imported)
        self.assertEqual(second.prefix_len, length - 1)
        phys = coordinator.mem_pool_device.translate_loc_from_full_to_hisparse_device(
            imported
        )
        for layer, tensor in coordinator.index_layers.items():
            index_pages = imported[:: self.page_size] // self.page_size
            self.assertTrue((tensor[index_pages] == layer + 17).all().item())
            actual = self.device_pool.kv_buffer[layer][phys[:4].long()]
            self.assertTrue(torch.equal(actual.cpu(), reference[layer, :4]))
        ops = []
        manifests = coordinator.store.resolve(page_keys)
        for key, shards in zip(page_keys, manifests, strict=True):
            ops.append(coordinator.store.prefix_candidate(key).publish_op_id)
            ops.extend(ref.op_id for ref in shards.values())
        coordinator.store.purge_offline(ops)

    @unittest.skipUnless(
        os.environ.get("SGLANG_TEST_HISPARSE_DATASYSTEM"), "requires DataSystem workers"
    )
    def test_datasystem_remote_rows_pd_snapshot(self):
        secret = secrets.token_hex(32)
        p = self._datasystem_coordinator(secret)
        d = self._datasystem_coordinator(secret)
        self.coordinator = d
        length = 2 * self.page_size + 1
        a = self._datasystem_req("pd-p", length)
        b = self._datasystem_req("pd-d", length)
        room = secrets.randbits(62)
        for req in (a, b):
            req.bootstrap_host, req.bootstrap_port, req.bootstrap_room = (
                "test-p",
                8998,
                room,
            )
            self._alloc_req_slot(req)
        src = self._alloc_kv(a, length)
        dst = self._alloc_kv(b, length, logical_only=True)
        self._write_device_patterns(src, length)
        src_pages = src[:: self.page_size] // self.page_size
        dst_pages = dst[:: self.page_size] // self.page_size
        for layer, tensor in p.index_layers.items():
            tensor[src_pages] = layer + 17
            tensor[dst_pages] = 249
        self.assertEqual(
            d.prepare_pd_receive(b, length, allow_prefix=True), self.page_size
        )
        d.mem_pool_host.alloc_paged_token_slots(
            d.req_to_host_pool,
            d.req_to_host_pool_allocated_len,
            b.kv.req_pool_idx,
            0,
            self.page_size,
        )
        self.assertIsNone(p.publish_pd_snapshot(a))
        offer = next(iter(p.handoff.senders.values()))
        tail = offer.state.pages[0, 2][1]
        expected_owner = os.environ.get("SGLANG_TEST_HISPARSE_OWNER_ID")
        if expected_owner:
            _, workers = offer.state.owner.store.locations([tail])[0]
            self.assertIn(expected_owner, workers)
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        d.admit_request_direct(b)
        for layer, tensor in d.index_layers.items():
            self.assertTrue((tensor[dst_pages[:-1]] == layer + 17).all().item())
            self.assertEqual(tensor[dst_pages[-1], 0].item(), layer + 17)
            self.assertEqual(
                tensor[
                    dst_pages[-1],
                    self.page_size * d.mem_pool_device.index_key_bytes_per_token,
                ].item(),
                layer + 17,
            )
            self._assert_kv_correct(
                d.req_to_device_buffer[b.kv.req_pool_idx, :length],
                torch.arange(length),
                layer,
                length,
            )
        self._cleanup_req(b, dst, logical_only=True)
        self.allocator.free(src)
        self._free_req_slot(a)

    def test_request_lifecycle_staging_path(self):
        """prefill -> staging DMA -> move_ready -> swap-in -> finish."""
        initial = self._get_initial_sizes()
        fill_len = self.page_size
        req = _make_req("staging-req", list(range(fill_len)))
        self._alloc_req_slot(req)

        kv_loc = self._alloc_kv(req, fill_len)
        self._write_device_patterns(kv_loc, fill_len)

        launched = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        move([req], launched)
        self.coordinator.admit_request_into_staging(req)
        self.assertTrue(req.hisparse_staging)

        get_device_module().synchronize()
        ready = self.coordinator.move_ready_reqs(KeyedReqList(ListKind.DECODING))
        self.assertEqual(len(ready), 1)
        self.assertFalse(req.hisparse_staging)
        self.assertTrue(self.coordinator._skip_first_backup[req.kv.req_pool_idx])

        tokens = self._build_topk_tokens(fill_len)
        batch = tokens.unsqueeze(0)
        rpi, sls = self._make_batch_tensors([req], [fill_len])

        locs = self._swap_in_selected_pages(rpi, sls, batch, layer_id=0)
        valid_n = min(fill_len, TOP_K)
        self.assertTrue(torch.all(locs[0, :valid_n] >= 0))
        self._assert_kv_correct(
            locs[0], tokens, layer_id=0, count=valid_n, msg="Staging: "
        )
        self._assert_matches_naive(rpi, sls, batch, locs, layer_id=0, msg="Staging: ")

        self._cleanup_req(req, kv_loc)
        self._assert_sizes_restored(initial, "staging_path")

    # ==================================================================
    # Test: Single-node staging host page allocation
    # ==================================================================
    def test_single_node_staging_allocates_paged_host_slots(self):
        """Single-node staging should allocate host slots at page granularity."""
        initial = self._get_initial_sizes()
        fill_len = self.page_size * 2 + 1
        rounded_len = (fill_len + self.page_size - 1) // self.page_size * self.page_size
        req = _make_req("single-node-staging-pages", list(range(fill_len)))
        self._alloc_req_slot(req)

        kv_loc = self._alloc_kv(req, fill_len)
        self._write_device_patterns(kv_loc, fill_len)

        launched = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        move([req], launched)
        self.coordinator.admit_request_into_staging(req)
        get_device_module().synchronize()
        ready = self.coordinator.move_ready_reqs(KeyedReqList(ListKind.DECODING))
        self.assertEqual(ready, [req])

        host_row = self.coordinator.req_to_host_pool[req.kv.req_pool_idx, :rounded_len]
        self.assertTrue(torch.all(host_row >= 0))
        self.assertEqual(torch.unique(host_row).numel(), rounded_len)
        self.assertEqual(
            int(self.coordinator.req_to_host_pool_allocated_len[req.kv.req_pool_idx]),
            rounded_len,
        )

        available_size = self.coordinator.mem_pool_host.available_size()
        next_host_index = self.coordinator.mem_pool_host.alloc_paged_token_slots(
            self.coordinator.req_to_host_pool,
            self.coordinator.req_to_host_pool_allocated_len,
            req.kv.req_pool_idx,
            fill_len,
            1,
        )
        # With page_size>1 the rounded-up staging allocation provides headroom,
        # so no new pages are needed.  With page_size=1 there is no headroom and
        # exactly one new page is allocated for the next token.
        expected_new_pages = 0 if fill_len < rounded_len else 1
        self.assertEqual(
            self.coordinator.mem_pool_host.available_size(),
            available_size - expected_new_pages,
        )
        self.assertTrue(torch.all(next_host_index >= 0))

        expected_total = rounded_len + expected_new_pages * self.page_size
        allocated_host_indices = self.coordinator.mem_pool_host.allocated_host_indices(
            self.coordinator.req_to_host_pool,
            req.kv.req_pool_idx,
            int(self.coordinator.req_to_host_pool_allocated_len[req.kv.req_pool_idx]),
        )
        self.assertEqual(allocated_host_indices.numel(), expected_total)

        self._cleanup_req(req, kv_loc)
        self._assert_sizes_restored(initial, "single_node_staging_pages")

    # ==================================================================
    # Test: Direct-to-host (PD separated) path
    # ==================================================================
    def test_request_lifecycle_direct_path(self):
        """alloc_logical_only -> host write -> admit_direct -> swap-in -> finish."""
        initial = self._get_initial_sizes()
        fill_len = DEVICE_BUFFER_SIZE + self.page_size
        req = _make_req("direct-req", list(range(fill_len)))
        self._alloc_req_slot(req)

        kv_loc = self._alloc_kv(req, fill_len, logical_only=True)
        self._populate_host_pool(req, fill_len)
        self.coordinator.admit_request_direct(req)

        self.assertFalse(req.staging)
        self.assertTrue(self.coordinator._skip_first_backup[req.kv.req_pool_idx])
        buf_tokens = self.coordinator.req_device_buffer_tokens[
            :, req.kv.req_pool_idx, :DEVICE_BUFFER_SIZE
        ]
        self.assertTrue(torch.all(buf_tokens == -1))

        tokens = self._build_topk_tokens(fill_len - 1)
        batch = tokens.unsqueeze(0)
        rpi, sls = self._make_batch_tensors([req], [fill_len])

        locs = self._swap_in_selected_pages(rpi, sls, batch, layer_id=0)
        self.assertTrue(torch.all(locs[0, :TOP_K] >= 0))
        self._assert_kv_correct(
            locs[0], tokens, layer_id=0, count=TOP_K, msg="Direct: "
        )
        self._assert_matches_naive(rpi, sls, batch, locs, layer_id=0, msg="Direct: ")

        self._cleanup_req(req, kv_loc, logical_only=True)
        self._assert_sizes_restored(initial, "direct_path")

    # ==================================================================
    # Test: PD decode prealloc host page allocation
    # ==================================================================
    def test_pd_decode_prealloc_hisparse_host_slots(self):
        """PD decode prealloc should allocate RDMA targets through the host pool."""
        initial = self._get_initial_sizes()
        fill_len = self.page_size * 2 + 1
        req = _make_req("pd-decode-prealloc", list(range(fill_len)))

        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.req_to_token_pool = self.req_to_token_pool
        queue.token_to_kv_pool_allocator = self.allocator
        queue.token_to_kv_pool = self.allocator.get_kvcache()
        queue.tree_cache = SimpleNamespace(
            evictable_size=lambda: 0,
            protected_size=lambda: 0,
            maybe_hand_to_session=lambda req: None,
        )
        queue.scheduler = SimpleNamespace(
            enable_hisparse=True,
            hisparse_coordinator=self.coordinator,
        )

        host_indices = queue._pre_alloc(req)
        self.assertEqual(host_indices.numel(), fill_len)
        self.assertTrue(torch.all(host_indices >= 0))
        self.assertTrue(
            torch.equal(
                host_indices,
                self.coordinator.req_to_host_pool[req.kv.req_pool_idx, :fill_len],
            )
        )
        self.assertEqual(req.kv.kv_allocated_len, fill_len)
        self.assertEqual(req.kv.kv_committed_len, fill_len)
        self.assertEqual(req.extend_end - req.prefix_len, fill_len)

        rounded_len = (fill_len + self.page_size - 1) // self.page_size * self.page_size
        self.assertEqual(
            int(self.coordinator.req_to_host_pool_allocated_len[req.kv.req_pool_idx]),
            rounded_len,
        )
        allocated_host_indices = self.coordinator.mem_pool_host.allocated_host_indices(
            self.coordinator.req_to_host_pool,
            req.kv.req_pool_idx,
            int(self.coordinator.req_to_host_pool_allocated_len[req.kv.req_pool_idx]),
        )
        self.assertEqual(allocated_host_indices.numel(), rounded_len)

        kv_loc = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, : req.kv.kv_allocated_len
        ].clone()
        self._cleanup_req(req, kv_loc, logical_only=True)
        self._assert_sizes_restored(initial, "pd_decode_prealloc_hisparse")

    # ==================================================================
    # Test: Batch multiple requests
    # ==================================================================
    def test_batch_multiple_requests(self):
        """Mix of short & long requests in batch: kernel correct + no leaks."""
        initial = self._get_initial_sizes()

        configs = [
            ("batch-short-0", self.page_size),
            ("batch-short-1", self.page_size),
            ("batch-long-0", DEVICE_BUFFER_SIZE + self.page_size),
            ("batch-long-1", DEVICE_BUFFER_SIZE + self.page_size * 2),
        ]

        reqs, kv_locs = [], []
        for rid, fl in configs:
            req = _make_req(rid, list(range(fl)))
            self._alloc_req_slot(req)
            is_long = fl > DEVICE_BUFFER_SIZE
            kv_loc = self._alloc_kv(req, fl, logical_only=is_long)
            if is_long:
                self._populate_host_pool(req, fl)
                self.coordinator.admit_request_direct(req)
            else:
                self._write_device_patterns(kv_loc, fl)
                self.coordinator.alloc_device_buffer(req)
            reqs.append(req)
            kv_locs.append(kv_loc)

        rpi, sls = self._make_batch_tensors(reqs, [c[1] for c in configs])
        top_k_batch = torch.stack(
            [
                # For long sequences pass fl-1 to exclude the "newest token" position
                # whose reserved device-buffer slot is not populated in unit tests.
                self._build_topk_tokens(fl - 1 if fl > DEVICE_BUFFER_SIZE else fl)
                for _, fl in configs
            ]
        )

        for lid in range(LAYER_NUM):
            locs = self._swap_in_selected_pages(rpi, sls, top_k_batch, lid)
            for i, (rid, fl) in enumerate(configs):
                vn = min(fl, TOP_K)
                self.assertTrue(
                    torch.all(locs[i, :vn] >= 0),
                    f"Req {rid}, layer {lid}: negative locs",
                )
                self._assert_kv_correct(
                    locs[i], top_k_batch[i], lid, vn, msg=f"{rid}: "
                )

        for i, req in enumerate(reqs):
            is_long = configs[i][1] > DEVICE_BUFFER_SIZE
            self._cleanup_req(req, kv_locs[i], logical_only=is_long)

        self._assert_sizes_restored(initial, "batch_multiple")


class TestDSV4HiSparseEagerBackup(unittest.TestCase):
    @unittest.skipUnless(is_cuda(), "DSV4 HiSparse runs on CUDA.")
    def test_page_sized_batch_uses_token_copy(self):
        from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator

        # 64 requests produce 64 scattered C4 tokens, not one contiguous page.
        batch_size = 64
        device_locs = torch.arange(batch_size, device=DEVICE) * 3 + 1
        host_locs = torch.arange(batch_size, device=DEVICE) * 64
        host_pool = Mock()
        host_pool.alloc_paged_token_slots.side_effect = host_locs.split(1)

        # Only the eager-backup state is needed; no model pools or TP group.
        coordinator = HiSparseCoordinator.__new__(HiSparseCoordinator)
        coordinator.device = DEVICE
        coordinator.is_dsv4_hisparse = True
        coordinator.compress_ratio = 4
        coordinator.device_buffer_size = DEVICE_BUFFER_SIZE
        coordinator._skip_first_backup = [False] * batch_size
        coordinator.req_to_device_buffer = device_locs[:, None]
        coordinator.req_to_host_pool = None
        coordinator.req_to_host_pool_allocated_len = None
        coordinator.mem_pool_host = host_pool
        coordinator.mem_pool_device = None
        coordinator.decode_backup_stream = get_device_module().Stream()
        coordinator.decode_producer_stream = None
        coordinator._backup_done_event = get_device_module().Event()
        coordinator._has_pending_backup = False

        # seq_len 5 produced compressed token 0, held in device-buffer slot 0.
        req_indices = torch.arange(batch_size)
        seq_lens = torch.full((batch_size,), 5, dtype=torch.int64)
        coordinator._eager_backup_previous_token(
            seq_lens.to(DEVICE), req_indices.to(DEVICE), seq_lens, req_indices
        )
        coordinator.wait_for_pending_backup()

        host_pool.backup_from_device_all_layer.assert_not_called()
        host_pool.backup_tokens_from_device_all_layer.assert_called_once()
        got_host, got_device = (
            host_pool.backup_tokens_from_device_all_layer.call_args.args
        )
        self.assertTrue(torch.equal(got_host, host_locs))
        self.assertTrue(torch.equal(got_device, device_locs))


if __name__ == "__main__":
    unittest.main()
