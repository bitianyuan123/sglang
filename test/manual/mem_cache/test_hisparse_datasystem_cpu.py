"""CPU coordinator tests. HISPARSE_DS_CONFIG selects real workers for the prefill/decode loop."""

import importlib.util
import json
import os
import sys
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from itertools import product
from pathlib import Path
from threading import Barrier, Event, get_ident
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import torch
from hisparse_onload import DrainError, PageTransfer, RowLayout, open_store
from hisparse_onload.ops import Completion
from hisparse_onload.testing import (
    Buffer,
    ConfirmedKVFixture,
    NativeKVFixture,
    fail_native_rows,
    load_test_sdk,
)

SGLANG = Path(__file__).resolve().parents[3]
SRT = SGLANG / "python/sglang/srt"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class CPUKernel:
    def prepare_decode(self, batch_size):
        self.num_real_reqs = torch.tensor([batch_size], dtype=torch.int32)

    def _run_swap_in_kernel(self, slots, lengths, top, layer, record_plan=False):
        assert record_plan and self.plan_only
        if hasattr(self, "replay_dst"):
            self._miss_src.copy_(top)
            self._miss_dst.copy_(self.replay_dst)
            self._miss_count.fill_(top.shape[1])
            return self._miss_dst
        self._miss_src[0, :2] = top[0]
        self.req_device_buffer_tokens[layer, 0, :2] = top[0]
        self._miss_dst[0, :2] = torch.tensor([9, 10])
        self._miss_count[0] = 2
        return self._miss_dst[:1]

    def release_request(self, req):
        pass

    def host_token_len(self, length):
        return length

    def admit_request_direct(self, req):
        self.preload_rows = self.req_to_host_pool[
            req.kv.req_pool_idx, : req.kv.kv_allocated_len
        ].clone()


class CPUC4Allocator:
    def __init__(self, pages=4):
        self.pool = SimpleNamespace(
            page_size=64,
            compress_ratio=4,
            bytes_per_page_padded=37440,
            kv_cache_total_dim=584,
            store_dtype=torch.uint8,
            kv_buffer=[
                torch.arange(pages * 37440)
                .remainder(251)
                .to(torch.uint8)
                .view(pages, -1)
            ],
            translate_loc_from_full_to_hisparse_device=lambda x: (
                x[(x + 1) % 4 == 0] // 4
            ),
        )

    def get_hisparse_kvcache(self):
        return self.pool

    def get_kvcache(self):
        return None


def cpu_modules():
    if os.environ.get("HISPARSE_DS_CONFIG"):
        from yr.datasystem import hisparse as sdk
    elif source := os.getenv("HS_NATIVE_SDK"):
        sdk = load(
            "sglang_source_sdk", Path(source) / "python/yr/datasystem/hisparse.py"
        )
    else:
        sdk = load_test_sdk()
    with patch.dict(sys.modules, {"yr.datasystem.hisparse": sdk}):
        handoff = load(
            "cpu_datasystem_pd", SRT / "managers/hisparse_datasystem_handoff.py"
        )
    names = {
        "sglang.srt.managers.hisparse_page_source": load(
            "cpu_datasystem_source", SRT / "managers/hisparse_page_source.py"
        ),
        "sglang.srt.managers.hisparse_datasystem_handoff": handoff,
        "yr.datasystem.hisparse": sdk,
        "sglang.srt.managers.hisparse_coordinator": SimpleNamespace(
            HiSparseCoordinator=CPUKernel,
            HiSparseAct=lambda *args: args,
            device_module=SimpleNamespace(Event=Mock),
        ),
        "sglang.srt.managers.scheduler_components.request_list": SimpleNamespace(
            move=lambda acts, dest: dest.extend(acts),
        ),
        "sglang.srt.mem_cache.allocator.hisparse": SimpleNamespace(
            DeepSeekV4HiSparseTokenToKVPoolAllocator=CPUC4Allocator,
        ),
        "sglang.srt.mem_cache.hisparse_memory_pool": SimpleNamespace(
            HiSparseDSATokenToKVPool=object
        ),
        "sglang.srt.runtime_context": SimpleNamespace(
            get_parallel=Mock(),
            get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
        ),
        "sglang.srt.environ": SimpleNamespace(envs=Mock()),
    }
    with patch.dict(sys.modules, names):
        coordinator = load(
            "cpu_datasystem_coordinator", SRT / "managers/hisparse_datasystem.py"
        )
        cache = load(
            "sglang.srt.mem_cache.hicache_storage", SRT / "mem_cache/hicache_storage.py"
        )
        storage = load(
            "cpu_datasystem_storage", SRT / "mem_cache/storage/datasystem.py"
        )
    return sdk, coordinator, cache, storage


class GrantEndpoint(NativeKVFixture):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.read_threads = []
        self.grants = {}
        self.prepared = []
        self.committed = []
        self.unbound = set()

    def prepare_native_reads(self, mode, grant_set, keys, *, trusted=False):
        assert trusted == (mode == "client")
        assert all(k in self.objects for k in keys)
        self.grants.setdefault(grant_set, set()).update(keys)
        self.prepared.extend(keys)

    def release_native_grants(self, grant_set, keys=None):
        if keys and grant_set in self.grants:
            self.grants[grant_set].difference_update(keys)
            if self.grants[grant_set]:
                return
        self.grants.pop(grant_set, None)

    def set_immutable_and_bind(
        self, key, value, *, grant_set, trusted, durable=False, dependencies=()
    ):
        assert trusted
        self.set_immutable(key, value, durable=durable, dependencies=dependencies)
        self.grants.setdefault(grant_set, set()).add(key)
        self.committed.append(key)
        return True

    def supports_native_reads(self):
        return True

    def native_read_intervals(self, mode, intervals, *, trusted):
        class Batch(list):
            native_calls = 1

            def compact_view(self, start, count):
                return b"".join(part.data for part in self[start : start + count])

        self.calls.append((mode, trusted, list(intervals)))
        self.read_threads.append(get_ident())
        self.unbound.update(
            key
            for key, _, _ in intervals
            if not any(key in grant for grant in self.grants.values())
        )
        return Batch(Buffer(self.objects[k][o : o + n]) for k, o, n in intervals)

    def release_native_reads(self):
        pass

    def native_read_stats(self):
        return {}


class IndexedC4Endpoint(GrantEndpoint):
    def __init__(self):
        import rows_memory

        super().__init__()
        self.backend = rows_memory.KVClient()

    def supports_native_rows(self):
        return True

    def native_row_backend(self):
        return self.backend

    def set_immutable(self, key, value, *, durable, dependencies=()):
        super().set_immutable(key, value, durable=durable, dependencies=dependencies)
        self.backend.Save(key, self.objects[key])


class RowTableFixture(dict):
    updates = 0
    reject = False

    def set(self, page, transfer, ref, valid):
        if self.reject:
            raise RuntimeError("local index unavailable")
        self[page] = transfer, ref, valid
        self.updates += 1


def index_fixture(transfer):
    transfer.native_rows = transfer.native_index = True
    transfer.native_rows_min = 1
    transfer.new_row_index = lambda layout: RowTableFixture()


def fixture_transfer(store):
    # Live tests replace this in-memory transport before opening the P/D session.
    with patch.dict(os.environ, HISPARSE_NATIVE_ROWS="0", HISPARSE_NATIVE_INDEX="0"):
        return PageTransfer(store)


class TestHostOnload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk, cls.coord, cls.cache, cls.plugin = cpu_modules()

    def setUp(self):
        self.client = NativeKVFixture()
        store = self.sdk.HiSparseStore(self.client, 128)
        c = self.coord.DataSystemCoordinator.__new__(self.coord.DataSystemCoordinator)
        self.c = c
        c.store = store
        c.requests = {}
        c._pd_prefixes = {}
        c._undrained_holds = []
        c._device_failure = None
        c.device = "cpu"
        c.page_size = c.top_k = 2
        c.device_buffer_size = 4
        c._plan_columns = torch.arange(c.top_k)
        c.item_size_bytes = 3
        c.compatibility_id = "weights_and_attention_v1"
        c.transfer = fixture_transfer(store)
        c.row_layout = RowLayout.linear(c.page_size, c.item_size_bytes)
        c.kv_layers = {0: torch.arange(48, dtype=torch.uint8).reshape(16, 3)}
        c.index_layers = {0: torch.arange(32, dtype=torch.uint8).reshape(8, 4)}
        c.mem_pool_device = SimpleNamespace(
            store_dtype=torch.uint8,
            translate_loc_from_full_to_hisparse_device=lambda x: x,
        )
        c.shards = {"kv0", "index0"}
        c.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(16).expand(2, -1)
        )
        c.req_to_host_pool = torch.full((2, 16), -1, dtype=torch.int64)
        c.req_to_device_buffer = torch.ones_like(c.req_to_host_pool)
        c.req_device_buffer_tokens = torch.full((1, 2, 5), 17, dtype=torch.int32)
        c.token_to_kv_pool_allocator = Mock()
        c.token_to_kv_pool_allocator.available_size.return_value = 8
        c.token_to_kv_pool_allocator.alloc_extend.side_effect = lambda *args: (
            torch.arange(6, 6 + args[-1])
        )
        c.ack_staging_queue = []
        c._miss_count = torch.zeros(2, dtype=torch.int32)
        c._miss_src = torch.zeros((2, 2), dtype=torch.int64)
        c._miss_dst = torch.zeros((2, 2), dtype=torch.int32)
        c._prefetch_groups = {}
        c._pool_layer_index = None
        c._is_shared_index_layer = [False]
        c._ready_shared_layers = ()
        c._skip_first_backup = [True, True]
        c.decode_producer_stream = None

    def req(self, slot, *, salt="tenant-a"):
        return SimpleNamespace(
            rid=str(slot),
            bootstrap_host="prefill-a",
            bootstrap_port=8998,
            bootstrap_room=74231,
            kv=SimpleNamespace(req_pool_idx=slot, holds_kv=False, kv_allocated_len=5),
            origin_input_ids=[2, 3, 4, 5, 6],
            input_embeds=None,
            multimodal_inputs=None,
            positional_embed_overrides=None,
            session=None,
            lora_id=None,
            bidir_prefix_len=-1,
            skip_radix_cache_insert=False,
            is_dllm=lambda: False,
            cache_salt=salt,
            extra_key=None,
            extend_end=5,
            prefix_len=0,
            storage_hit_length=0,
            _compute_max_prefix_len=lambda n: n - 1,
        )

    def test_indexer_queue_uses_real_request_slots_and_only_valid_pairs(self):
        c = self.c
        c._use_indexer_queue = True
        self.assertIsNone(c.indexer_queue)
        req = self.req(1)
        c.admit_request_into_staging(req)
        self.addCleanup(c.release_request, req)
        selected = torch.tensor([[4, 1], [7, 8]], dtype=torch.int64)
        with patch.object(c, "_apply_plan", wraps=c._apply_plan) as apply:
            c.swap_in_selected_pages(torch.tensor([1, 0]), torch.tensor([6, 0]), selected, 0)
            apply.assert_called_once_with([(1, 4, 9), (1, 1, 10)], 0)
        self.assertEqual(c.indexer_queue.counts["miss_rows"], 2)
        self.assertEqual(c.kv_layers[0][9:11].tolist(), [[12, 13, 14], [3, 4, 5]])

    def test_snapshot_and_compact_export_match_at_byte_limit(self):
        c = self.c
        src = torch.tensor([[2**40, 3], [9, 11], [8, 5]])
        dst = torch.tensor([[5, 2], [7, 1], [6, 0]], dtype=torch.int32)
        counts = torch.tensor([2, 0, 1], dtype=torch.int32)
        for dtype in (torch.int32, torch.int64):
            slots = torch.tensor(
                [1 if dtype == torch.int32 else 2**34, 2, 0], dtype=dtype
            )
            size = sum(t.nbytes for t in (src, dst, counts, slots))
            args = src, dst, counts, slots, c._plan_columns
            expected = self.coord.export_miss_plan(*args)
            snapshot = c._page_source.snapshot
            for limit in (0, size - 1, size):
                with self.subTest(dtype=dtype, limit=limit):
                    snapshot.limit = limit
                    self.assertEqual(
                        self.coord.export_miss_plan(*args, snapshot=snapshot), expected
                    )
                    native = self.coord.export_miss_plan(
                        *args, snapshot=snapshot, array_min=3
                    )
                    self.assertEqual(native.dtype, np.int64)
                    self.assertTrue(native.flags.c_contiguous)
                    self.assertEqual(native.tolist(), expected)
                    self.assertEqual(
                        self.coord.export_miss_plan(
                            *args, snapshot=snapshot, array_min=4
                        ),
                        expected,
                    )
        with self.assertRaisesRegex(ValueError, "miss counts"):
            snapshot.read(src, dst, counts + 1, slots)

    def test_uniform_native_plan_preserves_slot_ids_and_owns_rows(self):
        c = self.c
        c.transfer = PageTransfer(c.store, profile=True)
        src = torch.tensor([[2**36, 3, -1], [7, 8, -1]])
        dst = torch.tensor([[9, 10, -1], [11, 12, -1]], dtype=torch.int32)
        counts = torch.tensor([2, 2], dtype=torch.int32)
        slots = torch.tensor([2**34, 1])
        expected = self.coord.export_miss_plan(src, dst, counts, slots, torch.arange(3))
        snapshot = c._page_source.snapshot
        rows = snapshot.read(src, dst, counts, slots, array_min=4)
        src.fill_(-1)
        self.assertEqual(snapshot.read(src, dst, counts * 0, slots, array_min=4), [])
        self.assertEqual(rows.dtype, np.int64)
        self.assertTrue(rows.flags.c_contiguous)
        self.assertEqual(rows.tolist(), expected)
        self.assertEqual(snapshot.stats["uniform_miss_plans"], 1)

    @patch.dict(os.environ, HISPARSE_INDEXER_QUEUE="0")
    def test_graph_config_accepts_only_explicit_local_mapping(self):
        check = self.coord.DataSystemCoordinator.mapped_budget
        cfg = dict(local=dict(host="local", port=1), mapped_history_bytes=4096)
        self.assertEqual(check(cfg, graph=True), 4096)
        for change in (
            dict(owner=dict(host="remote", port=1)),
            dict(read_transport={}),
            dict(pd_handoff_secret_env="TEST"),
            dict(rh2d_mode="required"),
            dict(native_read_mode="client"),
            dict(native_read_mode="worker"),
            dict(mapped_history_bytes=True),
            dict(mapped_history_bytes=0),
        ):
            with self.assertRaises(ValueError):
                check(dict(cfg, **change), graph=True)
        with patch.dict(os.environ, HISPARSE_INDEXER_QUEUE="1"), self.assertRaises(ValueError):
            check(cfg)
        self.assertEqual(check({}), 0)

    def mapped(self, *, private=False):
        c = self.c
        if private:
            c.compatibility_id = None
        c.num_real_reqs = torch.ones(1, dtype=torch.int32)
        mapped = load("cpu_dsa_mapped", SRT / "managers/hisparse_mapped.py")
        c.store = self.sdk.HiSparseStore(self.client, 8 << 20)
        c.transfer = PageTransfer(c.store)
        c.mapped_reader = mapped.MappedDSAReader(c, 4 << 20)
        return c.mapped_reader

    def test_capture_never_uses_unbound_dummy_slots(self):
        c = self.c
        with self.assertRaisesRegex(RuntimeError, "requires mapped history"):
            c.prepare_graph_capture(2)
        reader = self.mapped()
        c.prepare_graph_capture(2)
        self.assertEqual(c.num_real_reqs.item(), 0)
        with patch.object(reader, "before_forward", wraps=reader.before_forward) as before:
            c.prepare_decode(1)
            before.assert_called_once_with()
        self.assertEqual(c.num_real_reqs.item(), 1)

    def test_mapped_full_pages_append_tail_and_slot_reuse(self):
        c, req = self.c, self.req(0)
        reader = self.mapped()
        for _ in range(2):
            c.admit_request_into_staging(req)
            state = c.requests[0]
            self.assertEqual(reader.pool.stats()["mapped_history_leases"], 2)
            table = reader.active[0].table
            ptr = table.data_ptr()
            self.assertEqual(reader.tables[0, 0].item(), ptr)
            self.assertEqual(reader.lengths.tolist(), [5, 0])
            self.assertEqual(reader.active[0].tail[0, 0].tolist(), [12, 13, 14])
            first, second, partial = table[0, :3].tolist()
            c._skip_first_backup[0] = False
            for n in (7, 8):
                c._eager_backup_previous_token(None, None, torch.tensor([n]), torch.tensor([0]))
            self.assertEqual(state.length, 7)
            self.assertEqual(reader.lengths[0].item(), 7)
            self.assertEqual(reader.tables[0, 0].item(), ptr)
            self.assertEqual(table[0, :2].tolist(), [first, second])
            self.assertNotEqual(table[0, 2].item(), partial)
            self.assertEqual(table[0, 3].item(), partial)
            self.assertEqual(reader.pool.stats()["mapped_history_leases"], 3)
            self.assertEqual(reader.active[0].tail[0, 0].tolist(), [3, 4, 5])
            c.release_request(req)
            self.assertEqual(reader.lengths[0], 0)
            self.assertFalse(reader.tables.any())
            self.assertEqual(reader.pool.stats()["mapped_history_leases"], 0)
            self.assertEqual(c.store.window_used, 0)
            self.assertFalse(reader.active)

    def test_mapped_rejects_before_install_and_releases_admission(self):
        c = self.c
        reader = self.mapped(private=True)
        reader.pool.budget = 1
        with self.assertRaises(BufferError):
            c.admit_request_into_staging(self.req(1))
        self.assertFalse(reader.active)
        self.assertFalse(c.requests)
        self.assertFalse(reader.tables.any())
        self.assertEqual(c.store.window_used, 0)

    def test_mapped_append_failure_stops_replay_but_allows_drain(self):
        c, req = self.c, self.req(0)
        reader = self.mapped(private=True)
        c.admit_request_into_staging(req)
        self.addCleanup(c.release_request, req)
        c._skip_first_backup[0] = False
        with patch.object(reader.pool, "bind_addresses", side_effect=BufferError):
            with self.assertRaises(BufferError):
                c._eager_backup_previous_token(None, None, torch.tensor([7]), torch.tensor([0]))
        with self.assertRaisesRegex(RuntimeError, "update failed"):
            c.prepare_decode(1)

    def defer_release(self, req):
        stream = Mock()
        event = stream.record_event.return_value
        event.query.return_value = False
        with patch.object(self.c, "decode_producer_stream", stream):
            self.c.release_request(req)
        stream.record_event.assert_called_once_with()
        stream.synchronize.assert_not_called()
        return event

    def test_mapped_stream_handoff_orders_only_the_previous_consumer(self):
        reader = self.mapped(private=True)
        first, second, third, producer = (Mock() for _ in range(4))
        reader.stream = first
        with (
            patch.object(reader.pool, "cuda", True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "current_stream", side_effect=[second, second, third]),
        ):
            reader.before_forward()
            reader.before_forward()
            reader._fence(producer)
        second.wait_stream.assert_called_once_with(first)
        self.assertEqual(
            [args.args[0] for args in third.wait_stream.call_args_list],
            [second, producer],
        )
        self.assertIs(reader.stream, third)
        for stream in (first, second, third, producer):
            stream.synchronize.assert_not_called()

    def test_mapped_retirement_rebind_preserves_prior_generation(self):
        c, req = self.c, self.req(0)
        reader = self.mapped(private=True)
        c.admit_request_into_staging(req)
        prior = c.requests[0]
        old = reader.active[0]
        event = self.defer_release(req)
        event.synchronize.assert_not_called()
        self.assertTrue(prior.pages)
        self.assertTrue(old.leases)
        self.assertFalse(reader.active or c.requests)
        self.assertEqual(reader.stats()["retiring_requests"], 1)
        self.assertEqual(reader.stats()["device_tail_bytes"], old.tail.nbytes)
        c.admit_request_into_staging(req)
        current = reader.active[0]
        self.assertNotEqual(current.table.data_ptr(), old.table.data_ptr())
        self.assertEqual(reader.stats()["mapped_history_leases"], 4)
        self.assertEqual(reader.tables[0, 0].item(), current.table.data_ptr())
        event.query.return_value = True
        c.prepare_decode(1)
        event.synchronize.assert_not_called()
        self.assertFalse(prior.pages or old.leases or reader.retired)
        self.assertEqual(reader.stats()["mapped_history_leases"], 2)
        self.assertEqual(reader.tables[0, 0].item(), current.table.data_ptr())
        c.release_request(req)
        self.assertEqual(c.store.window_used, 0)

    def test_mapped_retirement_pressure_waits_only_for_oldest_then_closes(self):
        c, req = self.c, self.req(0)
        reader = self.mapped(private=True)
        events = []
        for _ in range(3):
            c.admit_request_into_staging(req)
            events.append(self.defer_release(req))
        events[0].synchronize.assert_called_once_with()
        events[1].synchronize.assert_not_called()
        events[2].synchronize.assert_not_called()
        self.assertEqual(reader.stats()["retire_waits"], 1)
        self.assertEqual(reader.stats()["peak_retiring_requests"], reader.retire_limit)
        self.assertEqual(reader.stats()["mapped_history_leases"], 4)
        with patch.object(CPUKernel, "destroy", create=True):
            c.destroy()
        for event in events:
            event.synchronize.assert_called_once_with()
        self.assertEqual(reader.stats()["mapped_history_leases"], 0)
        self.assertEqual(reader.stats()["retired_requests"], 3)
        self.assertFalse(reader.retired or self.client.objects)

    def test_mapped_budget_retries_after_pending_release(self):
        c, req = self.c, self.req(0)
        reader = self.mapped(private=True)
        c.admit_request_into_staging(req)
        event = self.defer_release(req)
        acquire = reader.pool.bind_addresses

        def limited(store, refs):
            if reader.retired:
                raise BufferError("pending mapped history")
            return acquire(store, refs)

        with patch.object(reader.pool, "bind_addresses", side_effect=limited) as bind:
            c.admit_request_into_staging(req)
        self.assertEqual(bind.call_count, 2)
        event.synchronize.assert_called_once_with()
        self.assertEqual(reader.stats()["mapped_history_leases"], 2)
        c.release_request(req)
        self.assertEqual(c.store.window_used, 0)

    def test_mapped_unknown_completion_quarantines_request_and_lease(self):
        c, req = self.c, self.req(0)
        reader = self.mapped(private=True)
        c.admit_request_into_staging(req)
        state = c.requests[0]
        event = self.defer_release(req)
        event.query.side_effect = RuntimeError("device lost")
        with self.assertRaises(DrainError):
            c.prepare_decode(1)
        self.assertTrue(reader.quarantined and state.pages)
        self.assertEqual(reader.stats()["mapped_history_leases"], 2)
        self.assertIs(reader.retired[0].state, state)
        self.assertGreater(c.store.window_used, 0)
        with self.assertRaisesRegex(RuntimeError, "restart"):
            c.prepare_decode(1)

    def test_mapped_rejects_foreign_thread_before_scheduling_release(self):
        c, req = self.c, self.req(0)
        reader = self.mapped(private=True)
        c.admit_request_into_staging(req)
        with ThreadPoolExecutor(max_workers=1) as executor:
            with self.assertRaisesRegex(RuntimeError, "scheduler thread"):
                executor.submit(c.release_request, req).result()
        self.assertIn(0, c.requests)
        self.assertEqual(reader.stats()["mapped_history_leases"], 2)
        c.release_request(req)

    def test_mapped_failed_drain_keeps_aliases_and_lease(self):
        c, req = self.c, self.req(0)
        reader = self.mapped(private=True)
        c.admit_request_into_staging(req)
        stream = Mock()
        stream.record_event.side_effect = RuntimeError("device still reading")
        c.decode_producer_stream = stream
        with self.assertRaises(DrainError):
            c.release_request(req)
        self.assertTrue(reader.quarantined)
        self.assertIn(0, reader.active)
        self.assertIn(0, c.requests)
        self.assertTrue(reader.active[0].leases)
        self.assertGreater(c.store.window_used, 0)

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "set TRITON_INTERPRET=1")
    def test_mapped_real_miss_buffers_and_device_failure_mask(self):
        c, req = self.c, self.req(0)
        reader = self.mapped()
        c.admit_request_into_staging(req)
        name = "sglang.srt.managers.hisparse_mapped_kernels"
        if name in sys.modules:
            self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
        else:
            self.addCleanup(sys.modules.pop, name, None)
        load(name, SRT / "managers/hisparse_mapped_kernels.py")
        selected = torch.tensor([[1, 4], [0, 0]], dtype=torch.int64)
        with patch.object(c, "_apply_plan", side_effect=AssertionError("host plan")):
            for _ in range(2):
                c.kv_layers[0][9:11].zero_()
                c.swap_in_selected_pages(torch.tensor([0, 1]), torch.tensor([6, 0]), selected, 0)
                self.assertEqual(c.kv_layers[0][9:11].tolist(), [[3, 4, 5], [12, 13, 14]])
        targets = torch.tensor([[11, 12], [9, 10]], dtype=torch.int32)
        counts = torch.tensor([2, 9], dtype=torch.int32)
        result = targets.clone()
        args = (torch.tensor([0, 999]), c.num_real_reqs, counts, selected, targets, result)
        reader.consume((0,), *args)
        self.assertEqual(c.kv_layers[0][11:13].tolist(), [[3, 4, 5], [12, 13, 14]])
        before = c.kv_layers[0].clone()
        for error in ("conflict", "outside", "unbound", "count", "slot", "destination"):
            reader.status.zero_()
            reader.owners.zero_()
            result.fill_(42)
            counts[0] = 3 if error == "count" else 2
            args[0][0] = 1 if error == "slot" else 0
            targets[0, 0] = 12 if error == "conflict" else -1 if error == "destination" else 11
            selected[0, 0] = 5 if error == "outside" else 1
            if error == "unbound":
                reader.active[0].table[0, 0] = 0
            with self.assertRaisesRegex(RuntimeError, "mapped HiSparse plan failed"):
                reader.consume((0,), *args)
            self.assertTrue((result == -1).all())
            self.assertTrue(torch.equal(c.kv_layers[0], before))
        c.release_request(req)
        self.assertEqual(c.store.window_used, 0)

    def test_only_public_prefixes_require_candidate_sdk(self):
        c = self.coord
        args = {
            "token_to_kv_pool_allocator": Mock(),
            "num_draft_tokens": 0,
            "device": "cuda",
        }
        args["token_to_kv_pool_allocator"].get_kvcache.return_value = SimpleNamespace(
            index_kpool=1, kv_buffer=[torch.zeros(2, 2)], page_size=2
        )
        with (
            patch.object(
                c, "open_store", side_effect=RuntimeError("connect")
            ) as connect,
            patch.object(
                c, "get_parallel", return_value=SimpleNamespace(tp_size=1, pp_size=1)
            ),
        ):
            with self.assertRaisesRegex(ValueError, "pd_handoff_mode=adopt"):
                c.DataSystemCoordinator(datasystem={"native_read_prebind": "all"}, **args)
            with self.assertRaisesRegex(ValueError, "pd_handoff_mode=adopt"):
                c.DataSystemCoordinator(datasystem={"extent_pages": 4}, **args)
            for options in ({}, {"compatibility_id": "v1"}):
                with self.assertRaisesRegex(RuntimeError, "connect"):
                    c.DataSystemCoordinator(datasystem=options, **args)
                connect.assert_called_with({}, require_prefix_candidate=bool(options))

    def test_c4_requires_explicit_private_layout_before_opening_store(self):
        allocator = CPUC4Allocator()
        args = {
            "token_to_kv_pool_allocator": allocator,
            "device": "cuda",
            "num_draft_tokens": 0,
        }
        with patch.object(self.coord, "open_store") as connect:
            for config in (
                {},
                {"c4_storage": "auto"},
                {"c4_storage": "native", "compatibility_id": "prefix"},
                {"c4_storage": "native", "pd_handoff_mode": "adopt"},
            ):
                with self.subTest(config=config), self.assertRaises(ValueError):
                    self.coord.DataSystemCoordinator(datasystem=config, **args)
            with (
                patch.object(
                    self.coord,
                    "get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="decode"),
                ),
                self.assertRaisesRegex(ValueError, "without P/D"),
            ):
                self.coord.DataSystemCoordinator(
                    datasystem={"c4_storage": "native"}, **args
                )
            allocator.pool.bytes_per_page_padded = 37376
            with self.assertRaisesRegex(ValueError, "C4 page buffer"):
                self.coord.DataSystemCoordinator(
                    datasystem={"c4_storage": "native"}, **args
                )
            with self.assertRaisesRegex(TypeError, "DeepSeek V4 HiSparse allocator"):
                self.coord.DataSystemCoordinator(
                    datasystem={"c4_storage": "interleaved"},
                    token_to_kv_pool_allocator=Mock(),
                )
            connect.assert_not_called()

    def _c4_worker(self, mode, store, *, batch=1, top_k=2, device="cpu", config=None):
        allocator = CPUC4Allocator(4 * batch)
        allocator.pool.kv_buffer[0] = allocator.pool.kv_buffer[0].to(device)

        def init(worker, *, ingress_tokens, **kwargs):
            self.assertEqual(ingress_tokens, 64)
            worker.device = device
            worker.top_k = top_k
            worker.ack_staging_queue = []
            worker.decode_producer_stream = None
            worker._prefetch_groups = {}
            worker._is_shared_index_layer = [False]
            worker._pool_layer_index = None
            worker.req_device_buffer_tokens = torch.full(
                (1, batch, 65), -1, dtype=torch.int32, device=device
            )
            worker.mem_pool_device = allocator.pool
            worker.compress_ratio = allocator.pool.compress_ratio
            worker.page_size = allocator.pool.page_size
            worker.item_size_bytes = allocator.pool.kv_cache_total_dim
            worker.device_buffer_size = 64
            worker.enable_prefetch = False
            worker.req_to_token_pool = SimpleNamespace(
                req_to_token=torch.arange(1024 * batch, device=device).view(batch, -1)
            )
            worker.req_to_host_pool = torch.full(
                (batch, 256), -1, dtype=torch.int64, device=device
            )
            worker.req_to_device_buffer = torch.zeros_like(worker.req_to_host_pool)

        with (
            patch.object(CPUKernel, "__init__", init),
            (
                patch.object(self.coord, "open_store", return_value=store)
                if config is None
                else nullcontext()
            ) as connect,
        ):
            c = self.coord.DataSystemCoordinator(
                datasystem={**(config or {}), "c4_storage": mode, "extent_pages": 2},
                token_to_kv_pool_allocator=allocator,
                num_draft_tokens=0,
                device="cuda",
            )
        if connect is not None:
            connect.assert_called_once_with(
                {"extent_pages": 2}, require_prefix_candidate=False
            )
        else:
            self.addCleanup(c.store.release_native_reads)
        self.addCleanup(c._page_source.close)
        return c

    @patch.dict(
        os.environ,
        HISPARSE_READ_POLICY="exact",
        HISPARSE_NATIVE_ROWS="0",
        HISPARSE_NATIVE_INDEX="0",
        HISPARSE_PRIVATE_TAIL_BYTES="1048576",
    )
    def test_c4_private_extent_swap_and_aligned_decode(self):
        for mode in ("native", "interleaved"):
            with self.subTest(mode=mode):
                self._c4_roundtrip(mode, GrantEndpoint())
        if os.getenv("HISPARSE_TEST_ROWS_MEMORY") == "1":
            with patch.dict(
                os.environ,
                HISPARSE_NATIVE_ROWS="required",
                HISPARSE_NATIVE_INDEX="required",
                HISPARSE_NATIVE_ROWS_MIN="1",
                HISPARSE_SCOPED_READS="1",
                HISPARSE_MERGE_TAILS="1",
            ):
                for mode, intervals in (("native", 10), ("interleaved", 4)):
                    with self.subTest(indexed=mode):
                        stats = self._c4_roundtrip(mode, IndexedC4Endpoint())
                        self.assertEqual(stats["read_index_batches"], 3)
                        self.assertEqual(stats["read_index_bytes"], 5 * 584)
                        self.assertEqual(stats["read_index_intervals"], intervals)

    def _c4_roundtrip(self, mode, endpoint):
        store = self.sdk.HiSparseStore(
            endpoint,
            8 << 20,
            native_read_mode="client",
            native_read_trusted=True,
            extent_pages=2,
            integrity_mode="standard",
            profile=True,
        )
        c = self._c4_worker(mode, store)
        req = self.req(0)
        req.extend_end = 767
        c._skip_first_backup = [True]
        tensor = c.kv_layers[0]
        original = tensor.clone()

        def row(data, position):
            page, offset = divmod(position, 64)
            v, s = offset * 576, 64 * 576 + offset * 8
            return torch.cat((data[page, v : v + 576], data[page, s : s + 8]))

        c.admit_request_into_staging(req)
        self.addCleanup(c.release_request, req)
        state = c.requests[0]
        self.assertEqual(state.length, 191)
        self.assertTrue(torch.equal(c.req_to_host_pool[0, :191], torch.arange(191)))
        self.assertTrue(c.req_to_host_pool[0, 191:].eq(-1).all())
        self.assertFalse(state.holds)
        self.assertFalse(c.index_layers)
        parent = state.pages[0, 0][1].parent
        self.assertEqual(state.pages[0, 1][1].parent, parent)
        backing = endpoint.objects[parent.key]
        stride = 37440 if mode == "native" else 37376
        self.assertEqual(len(backing), 2 * stride)
        if mode == "interleaved":
            self.assertEqual(
                backing[: 584 * 128],
                b"".join(row(original, i).numpy().tobytes() for i in range(128)),
            )
        else:
            for page in range(2):
                offset = page * stride
                self.assertEqual(
                    backing[offset : offset + 37376],
                    original[page, :37376].numpy().tobytes(),
                )
        c.req_to_device_buffer[0, 64] = 193
        for length in range(768, 774):
            if length == 773:
                tensor[3, 576:1152] = original[3, 1152:1728]
                tensor[3, 36872:36880] = original[3, 36880:36888]
            c._eager_backup_previous_token(
                None, None, torch.tensor([length]), torch.tensor([0])
            )
            self.assertEqual(state.length, (length - 1) // 4)
        c._write_pipeline.seals.poll(drain=True)
        tensor.fill_(253)
        c.swap_in_selected_pages(
            torch.tensor([0]), torch.tensor([193]), torch.tensor([[63, 64]]), 0
        )
        self.assertTrue(torch.equal(row(tensor, 9), row(original, 63)))
        self.assertTrue(torch.equal(row(tensor, 10), row(original, 64)))
        c._apply_plan(np.array([[0, 191, 128], [0, 192, 255]], dtype=np.int64), 0)
        self.assertTrue(torch.equal(row(tensor, 128), row(original, 193)))
        self.assertTrue(torch.equal(row(tensor, 255), row(original, 194)))
        scattered = np.array([[0, 91, 64], [0, 1, 65], [0, 91, 66]], dtype=np.int64)
        c._apply_plan(scattered, 0)
        for _, source, dest in scattered:
            self.assertTrue(torch.equal(row(tensor, dest), row(original, source)))
        self.assertTrue(tensor[:, 37376:].eq(253).all())
        with self.assertRaisesRegex(ValueError, "hot slot"):
            c._apply_plan([(0, 1, 256)], 0)
        with self.assertRaisesRegex(ValueError, "P/D"):
            c.prepare_pd_receive(req, 767, allow_prefix=False)
        with self.assertRaisesRegex(ValueError, "P/D"):
            c.admit_request_direct(req)
        c.release_request(req)
        self.assertEqual(c.store.window_used, 0)
        self.assertFalse(endpoint.objects)
        return c.store.profile_snapshot()

    @patch.dict(
        os.environ,
        HISPARSE_SGLANG_C4_SLOTS="1",
        HISPARSE_SGLANG_C4_TAIL="1",
        HISPARSE_NATIVE_ROWS="0",
        HISPARSE_NATIVE_INDEX="0",
        HISPARSE_PRIVATE_TAIL_BYTES="37376",
        HISPARSE_PROFILE="1",
    )
    def test_c4_slot_lifetime_and_private_prefill_budget(self):
        from hisparse_onload.private_tail import PrivateTail

        store = self.sdk.HiSparseStore(self.client, 8 << 20, extent_pages=2)
        c = self._c4_worker("interleaved", store, batch=2)
        for lengths in ([], [5, 9], [4, 8], [3, 4, 12, 9]):
            seq = torch.tensor(lengths, dtype=torch.int64)
            idx = c._active_c4_rows(seq, seq.clone())
            selected = seq[:0] if idx is None else seq[idx]
            self.assertTrue(torch.equal(selected, seq[seq % 4 == 0]))
        with self.assertRaisesRegex(ValueError, "matching CPU"):
            c._active_c4_rows(seq, seq[:-1])
        a, b = self.req(0), self.req(1)
        for req in (a, b):
            req.extend_end = 767
            c.admit_request_into_staging(req)
            self.addCleanup(c.release_request, req)
        first = c.requests[0]
        self.assertIsInstance(first.pages[0, 2][1], PrivateTail)
        self.assertEqual(first.pages[0, 2][1].mask, (1 << 63) - 1)
        self.assertNotIsInstance(c.requests[1].pages[0, 2][1], PrivateTail)
        self.assertEqual(c.transfer.stats()["tail_used_bytes"], 37376)
        c.req_to_device_buffer[0, 64] = 193
        c.req_to_device_buffer[1, 11] = 267
        self.assertEqual(c._c4_backup_rows([(0, 191)]), [193])
        self.assertEqual(c._c4_backup_rows([(1, 11), (0, 192)]), [267, 193])
        self.assertEqual(c._page_source.snapshot.stats["c4_slot_hits"], 1)
        c.req_to_device_buffer = c.req_to_device_buffer.clone()
        c.req_to_device_buffer[0, 64] = 194
        self.assertEqual(c._c4_backup_rows([(0, 193)]), [194])
        with patch.object(CPUKernel, "alloc_device_buffer", create=True):
            c.alloc_device_buffer(a)
        self.assertIsNone(first.reserved_row)
        c.req_to_device_buffer[0, 64] = 195
        self.assertEqual(c._c4_backup_rows([(0, 194)]), [195])
        first.clear_indexes()
        self.assertIsNone(first.reserved_row)
        c.release_request(a)
        c.req_to_device_buffer[0, 64] = 196
        c.admit_request_into_staging(a)
        self.assertEqual(c._c4_backup_rows([(0, 191)]), [196])
        self.assertIsInstance(c.requests[0].pages[0, 2][1], PrivateTail)

    def test_c4_private_worker_replay(self):
        """Exercise the coordinator and PageTransfer with an injected CUDA or CPU miss plan."""
        config = os.getenv("HISPARSE_DS_CONFIG")
        device = os.getenv("HISPARSE_C4_DEVICE", "cpu")
        mode = os.getenv("HISPARSE_C4_STORAGE", "interleaved")
        cycles = int(os.getenv("HISPARSE_C4_CYCLES", "8" if config else "1"))
        if device not in ("cpu", "cuda") or not 1 <= cycles <= 128:
            raise ValueError("C4 replay requires cpu/cuda and 1..128 cycles")
        if config:
            settings = json.loads(Path(config).read_text())
            if settings.get("native_read_mode") not in ("worker", "client"):
                raise ValueError("C4 replay requires a native READ route")
            settings.update(
                namespace="c4-" + uuid4().hex,
                profile=True,
                native_read_prebind="lazy",
                native_read_prebind_bytes=0,
                native_commit_bind=False,
            )
            store = None
        else:
            settings = None
            endpoint = (
                IndexedC4Endpoint()
                if os.getenv("HISPARSE_TEST_ROWS_MEMORY") == "1"
                else GrantEndpoint()
            )
            store = self.sdk.HiSparseStore(
                endpoint,
                8 << 20,
                native_read_mode="client",
                native_read_trusted=True,
                extent_pages=2,
                integrity_mode="standard",
                profile=True,
            )
        batch, width = 4, 64
        c = self._c4_worker(
            mode, store, batch=batch, top_k=width, device=device, config=settings
        )
        slots = torch.arange(batch, device=device)
        slots_cpu = slots.cpu()
        c.replay_dst = (slots[:, None] * 256 + torch.arange(width, device=device)).int()
        c.req_to_device_buffer[:, width] = slots * 256 + 193
        lengths = torch.full((batch,), 193, device=device)
        buffer = c.kv_layers[0]
        original = buffer.clone()
        reqs = [self.req(i) for i in range(batch)]
        for req in reqs:
            req.extend_end = req.kv.kv_allocated_len = 767
            self.addCleanup(
                lambda req=req: (
                    c.release_request(req)
                    if req.kv.req_pool_idx in c.requests
                    else None
                )
            )

        def packed(data):
            return torch.cat(
                (data[:, :36864].reshape(-1, 576), data[:, 36864:37376].reshape(-1, 8)),
                dim=1,
            ).reshape(batch, 256, 584)

        def stamp():
            if device == "cuda":
                torch.cuda.synchronize()
            return perf_counter_ns()

        def backup(length):
            c._eager_backup_previous_token(
                None, None, torch.full((batch,), length), slots_cpu
            )

        expected = packed(original.cpu())
        samples = []
        warmup = int(bool(config))
        for iteration in range(-warmup, cycles):
            buffer.copy_(original)
            c._skip_first_backup = [True] * batch
            c.req_to_host_pool.fill_(-1)
            c.ack_staging_queue.clear()
            top = (
                torch.arange(width)[None, :] * 2 + slots_cpu[:, None] + iteration
            ) % 128
            top_device = top.to(device)
            start = stamp()
            for req in reqs:
                c.admit_request_into_staging(req)
            admitted = stamp()
            backup(768)
            submit = stamp()
            backup(769)
            submitted = stamp()
            c._write_pipeline.seals.poll(drain=True)
            sealed = stamp()
            for length in (770, 771, 772):
                backup(length)
            buffer[3::4, 576:1152].copy_(original[3::4, 1152:1728])
            buffer[3::4, 36872:36880].copy_(original[3::4, 36880:36888])
            append = stamp()
            backup(773)
            appended = stamp()
            buffer.fill_(253)
            before = c.store.profile_snapshot()
            read = stamp()
            c.swap_in_selected_pages(slots, lengths, top_device, 0)
            read_done = stamp()
            after = c.store.profile_snapshot()
            plan = np.asarray(
                [(i, 191 + k, i * 256 + 128 + k) for i in range(batch) for k in (0, 1)],
                dtype=np.int64,
            )
            boundary = stamp()
            c._apply_plan(plan, 0)
            boundary_done = stamp()
            result = packed(buffer.cpu())
            self.assertTrue(
                torch.equal(result[:, :width], expected[slots_cpu[:, None], top])
            )
            self.assertTrue(torch.equal(result[:, 128:130], expected[:, 193:195]))
            self.assertTrue(buffer[:, 37376:].eq(253).all())
            intervals = after.get("read_index_intervals", 0) - before.get(
                "read_index_intervals", 0
            )
            read_bytes = after.get("read_index_bytes", 0) - before.get(
                "read_index_bytes", 0
            )
            if os.getenv("HISPARSE_NATIVE_INDEX") == "required":
                self.assertEqual(
                    after["read_index_batches"] - before.get("read_index_batches", 0), 1
                )
                self.assertEqual(read_bytes, batch * width * 584)
                self.assertEqual(
                    intervals, batch * width * (2 if mode == "native" else 1)
                )
            retire = stamp()
            for req in reqs:
                c.release_request(req)
            retired = stamp()
            self.assertFalse(c.requests)
            self.assertEqual(c.store.window_used, 0)
            if iteration >= 0:
                samples.append(
                    {
                        "prefill_ns": admitted - start,
                        "seal_submit_ns": submitted - submit,
                        "seal_drain_ns": sealed - submitted,
                        "append_ns": appended - append,
                        "swap_ns": read_done - read,
                        "boundary_ns": boundary_done - boundary,
                        "retire_ns": retired - retire,
                        "intervals": intervals,
                        "indexed_bytes": read_bytes,
                    }
                )
        if config or "HISPARSE_C4_CYCLES" in os.environ:
            report = {
                "source": "injected_c4_misses",
                "live_workers": bool(config),
                "layout": c.c4_storage.identity,
                "device": device,
                "route": c.store.native_read_mode,
                "extent_pages": 2,
                "requests": batch,
                "misses": width,
                "prebind": "lazy",
                "slots": c._c4_slots,
                "prefill_tail": c._page_source.c4_prefill_tail,
                "warmup": warmup,
                "samples": samples,
                "sdk": c.store.profile_snapshot(),
                "transfer": c.transfer.stats(),
                "plans": c._page_source.snapshot.stats,
                "native": c.store.native_read_stats(),
            }
            print(json.dumps(report, sort_keys=True))

    def purge_prefixes(self, store, keys):
        op_ids = []
        for key, shards in zip(keys, store.resolve(keys), strict=True):
            if shards:
                op_ids.append(store.prefix_candidate(key).publish_op_id)
                op_ids.extend(ref.op_id for ref in shards.values())
        store.purge_offline(op_ids)

    def test_repeated_decode_uses_bounded_host_cache(self):
        from hisparse_onload.host_cache import HostPageCache

        c, req = self.c, self.req(0)
        c.compatibility_id = None
        cache = HostPageCache(24, pin_memory=False)
        self.addCleanup(cache.close)
        c.transfer = PageTransfer(c.store, host_cache=cache, admission_hits=1, profile=True)
        c.admit_request_into_staging(req)
        self.addCleanup(lambda: c.release_request(req) if 0 in c.requests else None)
        indices = torch.tensor([0])
        length = torch.tensor([5])
        selected = torch.tensor([[1, 3]])
        expected = c.kv_layers[0][[1, 3]].clone()
        for _ in range(2):
            locs = c.swap_in_selected_pages(indices, length, selected, 0)[0].long()
            self.assertTrue(torch.equal(c.kv_layers[0][locs], expected))
        self.assertGreaterEqual(c.transfer.stats().get("read_host_cache_pages", 0), 2)
        c.release_request(req)
        self.assertEqual(cache.stats()["resident_bytes"], 0)

    def test_prefill_prefix_decode_and_release(self):
        c = self.c
        config = os.environ.get("HISPARSE_DS_CONFIG")
        if config:
            c.store = open_store(json.loads(Path(config).read_text()))
            c.transfer = PageTransfer(c.store)
        salt = uuid4().hex
        a, b = self.req(0, salt=salt), self.req(1, salt=salt)
        keys = c._prefix_keys(a, 5)
        if config:
            self.addCleanup(self.purge_prefixes, c.store, keys)
            self.addCleanup(lambda: c.release_request(a) if 0 in c.requests else None)
        kv = c.kv_layers[0].clone()
        index = c.index_layers[0].clone()
        c.admit_request_into_staging(a)
        self.assertTrue(a.hisparse_staging)
        self.assertEqual(len(keys), 2)
        if config:
            manifests = c.store.resolve(keys)
            self.assertTrue(all(set(page) == c.shards for page in manifests))
            refs = [ref for page in manifests for ref in page.values()]
            placements = c.store.locations(refs)
            expected_owner = os.environ.get("HISPARSE_EXPECTED_OWNER_ID")
            for ref, (size, workers) in zip(refs, placements, strict=True):
                self.assertEqual(size, ref.size)
                self.assertTrue(workers)
                if expected_owner:
                    self.assertIn(expected_owner, workers)
        c.index_layers[0][3:5].zero_()
        restored = c.restore_prefill_prefixes(SimpleNamespace(reqs=[b]))
        self.assertEqual(b.prefix_len, 4)
        self.assertEqual(restored[b.rid].tolist(), [6, 7, 8, 9])
        self.assertTrue(torch.equal(c.kv_layers[0][6:10], kv[:4]))
        self.assertTrue(torch.equal(c.index_layers[0][3:5], index[:2]))
        c._eager_backup_previous_token(None, None, torch.tensor([6]), torch.tensor([0]))
        c._eager_backup_previous_token(None, None, torch.tensor([7]), torch.tensor([0]))
        self.assertEqual(c.requests[0].length, 6)
        locs = c.swap_in_selected_pages(
            torch.tensor([0]), torch.tensor([7]), torch.tensor([[2, 5]]), 0
        )
        self.assertTrue(torch.equal(c.kv_layers[0][locs[0].long()], kv[[2, 1]]))
        self.assertEqual(c.store.window_used, 0)
        private_store = c.requests[0].owner.store
        _, tail = c.requests[0].pages[0, 2]
        self.assertEqual(private_store.query_commit(tail.op_id), tail)
        c.release_request(a)
        self.assertIsNone(private_store.query_commit(tail.op_id))
        self.assertNotIn(0, c.requests)
        if not config:
            self.assertFalse(any(self.client.refcounts.values()))
        self.assertTrue(all(c.store.resolve(keys)))
        self.assertFalse(
            any(c.store.resolve(c._prefix_keys(self.req(1, salt="other"), 5)))
        )

    def test_conflicting_public_page_keeps_current_request_private(self):
        c = self.c
        a, b = self.req(0), self.req(1)
        c.publish_finished_prefill(a)
        c.kv_layers[0][0:4] += 3
        expected = c.kv_layers[0][0:4].clone()
        self.assertEqual(c.publish_finished_prefill(b), 0)
        c.admit_request_into_staging(b)
        self.assertFalse(c.requests[1].holds)
        c._apply_plan([(1, 0, 9), (1, 3, 10)], 0)
        self.assertTrue(torch.equal(c.kv_layers[0][[9, 10]], expected[[0, 3]]))
        c.release_request(b)
        c.restore_prefill_prefixes(SimpleNamespace(reqs=[a]))
        self.assertTrue(torch.equal(c.kv_layers[0][6:10], expected - 3))

    def test_prefix_publishers_keep_their_own_history(self):
        a, client = self.c, self.client
        self.setUp()
        b = self.c
        b.store = self.sdk.HiSparseStore(client, 128)
        config = os.environ.get("HISPARSE_DS_CONFIG")
        salt = uuid4().hex
        req = self.req(0, salt=salt)
        keys = a._prefix_keys(req, 5)
        for c in (a, b):
            if config:
                c.store = open_store(json.loads(Path(config).read_text()))
            c.transfer = PageTransfer(c.store)
        if config:
            self.addCleanup(self.purge_prefixes, a.store, keys)

        original = a.transfer.write
        writes = []

        def fail_on_second(*args, **kwargs):
            if writes:
                raise OSError("interrupted candidate")
            ref = original(*args, **kwargs)
            writes.append(ref)
            return ref

        with (
            patch.object(a.transfer, "write", side_effect=fail_on_second),
            self.assertRaisesRegex(OSError, "interrupted candidate"),
        ):
            a.publish_finished_prefill(req)
        self.assertEqual(b.store.resolve(keys), [None, None])

        a.kv_layers[0][:4] += 10
        a.index_layers[0][:2] += 30
        barrier = Barrier(2)

        def compete(c):
            original = c.transfer.write
            first = True

            def rendezvous(*args, **kwargs):
                nonlocal first
                ref = original(*args, **kwargs)
                if first:
                    first = False
                    barrier.wait(timeout=30)
                return ref

            with patch.object(c.transfer, "write", side_effect=rendezvous):
                return c.publish_finished_prefill(req)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(compete, (a, b)))
        self.assertCountEqual(results, [None, 0])
        winner, loser = (a, b) if results[0] is None else (b, a)
        with patch.object(
            winner.transfer, "write", wraps=winner.transfer.write
        ) as repeat_write:
            self.assertIsNone(winner.publish_finished_prefill(req))
            repeat_write.assert_not_called()
        for page, shards in enumerate(winner.store.resolve(keys)):
            for role, expected in (
                ("kv0", winner.kv_layers[0][page * 2 : page * 2 + 2]),
                ("index0", winner.index_layers[0][page]),
            ):
                with winner.store.acquire_read(shards[role]) as lease:
                    self.assertEqual(bytes(lease.view), expected.numpy().tobytes())

        loser.admit_request_into_staging(req)
        try:
            self.assertFalse(loser.requests[0].holds)
            original = loser.kv_layers[0][:4].clone()
            loser._apply_plan([(0, 0, 9), (0, 3, 10)], 0)
            torch.testing.assert_close(loser.kv_layers[0][[9, 10]], original[[0, 3]])
        finally:
            loser.release_request(req)
        tail = self.req(1, salt=salt)
        tail.prefix_len = 2
        tail.kv.holds_kv = True
        self.assertFalse(loser.restore_prefill_prefixes(SimpleNamespace(reqs=[tail])))
        self.assertEqual(tail.prefix_len, 2)
        loser.token_to_kv_pool_allocator.alloc_extend.assert_not_called()

    def test_chunk_continuation_requires_matching_kv_and_indexer(self):
        c = self.c
        c.publish_finished_prefill(self.req(0))
        for tensor in (c.index_layers[0], c.kv_layers[0]):
            with self.subTest(shape=tensor.shape):
                b = self.req(1)
                b.prefix_len = 2
                b.kv.holds_kv = True
                tensor[0, 0] += 1
                try:
                    self.assertFalse(
                        c.restore_prefill_prefixes(SimpleNamespace(reqs=[b]))
                    )
                    self.assertEqual((b.prefix_len, b.storage_hit_length), (2, 0))
                    c.token_to_kv_pool_allocator.alloc_extend.assert_not_called()
                finally:
                    tensor[0, 0] -= 1

    def test_chunk_continuation_owns_imported_pages(self):
        c = self.c
        c.publish_finished_prefill(self.req(0))
        b = self.req(1)
        b.kv.holds_kv = True
        b.prefix_len = 2
        c.restore_prefill_prefixes(SimpleNamespace(reqs=[b]))
        self.assertEqual(b.prefix_len, 4)
        self.assertEqual(b.storage_hit_length, 2)
        self.assertEqual(c.req_to_token_pool.req_to_token[1, :4].tolist(), [0, 1, 6, 7])
        self.assertEqual(c.requests, {})

    def test_prefix_hits_reuse_one_manifest_lookup_per_admission(self):
        self._check_manifest_lookups(0)

    def test_overlapping_requests_share_only_the_prefix_manifest(self):
        if not hasattr(self.c.store, "_live_manifests"):
            self.skipTest("requires a live manifest SDK")
        self._check_manifest_lookups(65536)

    def _check_manifest_lookups(self, budget):
        c = self.c
        with patch.dict(os.environ, HISPARSE_LIVE_MANIFEST_BYTES=str(budget)):
            c.store = self.sdk.HiSparseStore(self.client, 128)
            c.transfer = PageTransfer(c.store)
        a, b = self.req(0), self.req(1)
        c.publish_finished_prefill(a)
        with patch.object(self.client, "get", wraps=self.client.get) as get:
            c.admit_request_into_staging(a)
            c.restore_prefill_prefixes(SimpleNamespace(reqs=[b]))
        manifests = [
            len(call.args[0])
            for call in get.call_args_list
            if ".manifest." in call.args[0][0]
        ]
        batch = [2] if hasattr(c.store, "resolve_snapshot") else [2, 1, 1]
        self.assertEqual(manifests, batch if budget else batch * 2)
        self.assertEqual(len(c.requests[0].holds), 2)
        self.assertEqual(b.prefix_len, 4)
        c.release_request(a)
        self.assertFalse(any(self.client.refcounts.values()))

    def test_missing_index_truncates_prefix(self):
        c = self.c
        a = self.req(0)
        c.admit_request_into_staging(a)
        (tail,) = c.store.resolve([c._prefix_keys(a, 5)[1]])
        del self.client.objects[tail["index0"].key]
        b = self.req(1)
        c.restore_prefill_prefixes(SimpleNamespace(reqs=[b]))
        self.assertEqual(b.prefix_len, 2)

    def fail_next_retain(self, missing):
        increase = self.client.increase_refs
        injected = False

        def acquire(keys):
            nonlocal injected
            if not injected and missing in keys:
                injected = True
                increase([key for key in keys if key != missing])
                return [missing]
            return increase(keys)

        return patch.object(self.client, "increase_refs", side_effect=acquire)

    def test_partial_retain_truncates_only_one_request(self):
        c = self.c
        a, b = self.req(0), self.req(1)
        c.publish_finished_prefill(a)
        _, second = c.store.resolve(c._prefix_keys(a, 5))
        c.token_to_kv_pool_allocator.alloc_extend.side_effect = [
            torch.arange(6, 8),
            torch.arange(8, 12),
        ]
        with self.fail_next_retain(second["index0"].key):
            restored = c.restore_prefill_prefixes(SimpleNamespace(reqs=[a, b]))
        self.assertEqual((a.prefix_len, a.storage_hit_length), (2, 2))
        self.assertEqual((b.prefix_len, b.storage_hit_length), (4, 4))
        self.assertEqual(restored[a.rid].tolist(), [6, 7])
        self.assertEqual(restored[b.rid].tolist(), [8, 9, 10, 11])
        torch.testing.assert_close(c.kv_layers[0][6:8], c.kv_layers[0][:2])
        torch.testing.assert_close(c.kv_layers[0][8:12], c.kv_layers[0][:4])
        torch.testing.assert_close(c.index_layers[0][3:4], c.index_layers[0][:1])
        torch.testing.assert_close(c.index_layers[0][4:6], c.index_layers[0][:2])
        self.assertFalse(any(self.client.refcounts.values()))

    def test_incremental_decode_from_local_tail_then_sealed_page(self):
        from hisparse_onload.private_tail import PrivateTail

        c = self.c
        c.kv_layers[1] = c.kv_layers[0] + 41
        with patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="12"):
            c.transfer = PageTransfer(c.store, profile=True)
        state = c.requests[0] = c._new_state("growing")
        self.addCleanup(state.close)
        c._write_rows(state, 0, [0], c.kv_layers, decode=True)
        self.assertFalse(self.client.objects)
        self.assertEqual(c.transfer.tail_pool.used, 12)
        for layer in c.kv_layers:
            self.assertIsInstance(state.pages[layer, 0][1], PrivateTail)
            c._apply_plan([(0, 0, 5)], layer)
            torch.testing.assert_close(c.kv_layers[layer][5], c.kv_layers[layer][0])
        c._write_rows(state, 1, [1], c.kv_layers, decode=True)
        self.assertEqual(state.length, 2)
        self.assertEqual(c.transfer.tail_pool.used, 0)
        for layer in c.kv_layers:
            c._apply_plan([(0, 0, 5), (0, 1, 6)], layer)
            torch.testing.assert_close(c.kv_layers[layer][5:7], c.kv_layers[layer][:2])
        c._write_rows(state, 2, [2], c.kv_layers, decode=True)
        state.close()
        self.assertFalse(self.client.objects)
        self.assertEqual(c.transfer.tail_pool.used, 0)

    @patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="24",
                HISPARSE_ASYNC_SEAL_DEPTH="2", HISPARSE_ASYNC_SEAL_WORKERS="2")
    def test_decode_seals_layers_out_of_order_while_next_page_is_written(self):
        from hisparse_onload.private_tail import PrivateTail

        c = self.c
        c.kv_layers[1] = c.kv_layers[0] + 40
        c.transfer = PageTransfer(c.store, profile=True)
        state = c.requests[0] = c._new_state("overlap")
        self.addCleanup(c._write_pipeline.close)
        self.addCleanup(state.close)
        c._write_rows(state, 0, [0], c.kv_layers, decode=True)
        store = state.owner.store
        allow, started = Event(), Event()
        commit = store.commit

        def delayed(lease):
            if lease.op_id.endswith("kv0"):
                started.set()
                if not allow.wait(5):
                    raise TimeoutError("first layer not released")
            return commit(lease)

        with patch.object(store, "commit", side_effect=delayed):
            try:
                c._write_rows(state, 1, [1], c.kv_layers, decode=True)
                self.assertTrue(started.wait(5))
                state.seals.jobs[-1][0].result(timeout=5)
                c._write_rows(state, 2, [2], c.kv_layers, decode=True)
                self.assertEqual(state.length, 3)
                self.assertTrue(state.pages[0, 0][1].complete)
                self.assertNotIsInstance(state.pages[1, 0][1], PrivateTail)
                for layer, tensor in c.kv_layers.items():
                    c._apply_plan([(0, 0, 6), (0, 1, 7), (0, 2, 8)], layer)
                    torch.testing.assert_close(tensor[6:9], tensor[:3])
            finally:
                allow.set()
            state.seals.drain()
        for layer, tensor in c.kv_layers.items():
            ref = state.pages[layer, 0][1]
            self.assertEqual(ref.op_id, f"page0_1_1kv{layer}")
            with store.acquire_read(ref) as read:
                self.assertEqual(bytes(read.view), bytes(tensor[:2].flatten().tolist()))
        self.assertEqual(c.transfer.stats()["seal_confirmed"], 2)
        state.close()
        self.assertFalse(self.client.objects)
        self.assertEqual((c.transfer.tail_pool.used, c.store.window_used), (0, 0))

    @patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="24", HISPARSE_ASYNC_SEAL_DEPTH="2")
    def test_private_sealing_never_applies_to_legacy_pd_or_prefill(self):
        from hisparse_onload.private_tail import PrivateTail

        c = self.c
        c.transfer = PageTransfer(c.store, profile=True)
        self.addCleanup(c._write_pipeline.close)
        for mode in ("prefill", "direct_ready", "handoff_key", "pd_prefix_len"):
            with self.subTest(mode=mode):
                state = c._new_state(mode)
                try:
                    if mode != "prefill":
                        setattr(state, mode, True)
                    c._write_rows(state, 0, [0], c.kv_layers, decode=mode != "prefill")
                    c._write_rows(state, 1, [1], c.kv_layers, decode=mode != "prefill")
                    self.assertNotIsInstance(state.pages[0, 0][1], PrivateTail)
                    self.assertIsNone(state.seals)
                finally:
                    state.close()
        self.assertEqual(c.transfer.stats().get("seal_submitted", 0), 0)

    @patch.dict(
        os.environ,
        HISPARSE_PRIVATE_TAIL_BYTES="24",
        HISPARSE_ASYNC_SEAL_DEPTH="2",
        HISPARSE_ASYNC_SEAL_WORKERS="2",
    )
    def test_release_skips_unrelated_outstanding_seal(self):
        c = self.c
        c.transfer = PageTransfer(c.store, profile=True)
        self.addCleanup(c._write_pipeline.close)
        for slot in (0, 1):
            state = c.requests[slot] = c._new_state(str(slot))
            c._write_rows(state, 0, [0], c.kv_layers, decode=True)
        first = c.requests[0]
        entered, allow = Event(), Event()
        commit = first.owner.store.commit

        def delayed(lease):
            entered.set()
            if not allow.wait(5):
                raise TimeoutError("first seal was not released")
            return commit(lease)

        with patch.object(first.owner.store, "commit", side_effect=delayed):
            try:
                c._write_rows(first, 1, [1], c.kv_layers, decode=True)
                self.assertTrue(entered.wait(5))
                c._write_rows(c.requests[1], 1, [2], c.kv_layers, decode=True)
                c.release_request(self.req(1))
                self.assertEqual(c.transfer.stats()["seal_confirmed"], 1)
                self.assertTrue(first.pages[0, 0][1].complete)
            finally:
                allow.set()
            c.release_request(self.req(0))
        self.assertEqual(c.transfer.stats()["seal_confirmed"], 2)
        self.assertFalse(c.requests or self.client.objects)

    @patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="24", HISPARSE_ASYNC_SEAL_DEPTH="2")
    def test_release_waits_for_decode_commit_before_closing_private_owner(self):
        c = self.c
        c.transfer = PageTransfer(c.store, profile=True)
        state = c.requests[0] = c._new_state("releasing")
        self.addCleanup(c._write_pipeline.close)
        c._write_rows(state, 0, [0], c.kv_layers, decode=True)
        store = state.owner.store
        allow, draining = Event(), Event()
        commit = store.commit
        drain = c._write_pipeline.seals.drain_store

        def delayed(lease):
            if not allow.wait(5):
                raise TimeoutError("commit not released")
            return commit(lease)

        def on_drain(owner):
            self.assertIs(owner, store)
            draining.set()
            drain(owner)

        with (patch.object(store, "commit", side_effect=delayed),
              patch.object(c._write_pipeline.seals, "drain_store", side_effect=on_drain),
              patch.object(state.owner, "close", wraps=state.owner.close) as close,
              ThreadPoolExecutor(1) as worker):
            c._write_rows(state, 1, [1], c.kv_layers, decode=True)
            release = worker.submit(c.release_request, self.req(0))
            try:
                self.assertTrue(draining.wait(5))
                close.assert_not_called()
                self.assertFalse(release.done())
            finally:
                allow.set()
            release.result(timeout=5)
            close.assert_called_once()
        self.assertFalse(c.requests or self.client.objects)
        self.assertEqual((c.transfer.tail_pool.used, c.store.window_used), (0, 0))

    @patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="24", HISPARSE_ASYNC_SEAL_DEPTH="2")
    def test_failed_private_seal_rejects_decode_and_destroy_drains_all_owners(self):
        c = self.c
        c.transfer = PageTransfer(c.store, profile=True)
        state = c.requests[0] = c._new_state("failure")
        c._write_rows(state, 0, [0], c.kv_layers, decode=True)
        with patch.object(state.owner.store, "commit", side_effect=OSError("offline")):
            c._write_rows(state, 1, [1], c.kv_layers, decode=True)
            with self.assertRaisesRegex(RuntimeError, "seal failed"):
                state.seals.drain()
        with self.assertRaisesRegex(RuntimeError, "seal failed"):
            c._apply_plan([(0, 0, 6)], 0)
        with self.assertRaisesRegex(RuntimeError, "seal failed"):
            c._write_rows(state, 2, [2], c.kv_layers, decode=True)
        self.assertEqual(state.length, 2)
        with patch.object(CPUKernel, "destroy", create=True) as destroy:
            with self.assertRaisesRegex(RuntimeError, "seal failed"):
                c.destroy()
            destroy.assert_called_once()
        self.assertIsNone(c._write_pipeline.seals.executor)
        self.assertFalse(state.pages or c.requests or self.client.objects)
        self.assertEqual(c.store.window_used, 0)

    def test_lost_retirement_ack_does_not_expose_mixed_layers(self):
        c = self.c
        c.kv_layers[1] = c.kv_layers[0] + 25
        state = c.requests[0] = c._new_state("retirement")
        self.addCleanup(state.close)
        c._write_rows(state, 0, [0], c.kv_layers)
        deleted = []
        discard = state.owner.discard

        def lost_ack(ref):
            discard(ref)
            deleted.append(ref)
            if len(deleted) == 2:
                raise OSError("lost reply")

        with patch.object(state.owner, "discard", side_effect=lost_ack):
            c._write_rows(state, 1, [1], c.kv_layers, decode=True)
        self.assertEqual(state.length, 2)
        self.assertEqual(len(state.retired), 1)
        for layer in c.kv_layers:
            c._apply_plan([(0, 0, 5), (0, 1, 6)], layer)
            torch.testing.assert_close(c.kv_layers[layer][5:7], c.kv_layers[layer][:2])
        c._write_rows(state, 2, [2], c.kv_layers, decode=True)
        self.assertFalse(state.retired)

    def test_private_layer_pipeline_joins_before_page_switch(self):
        c = self.c
        c.kv_layers[1] = c.kv_layers[0] + 41
        c.transfer = PageTransfer(c.store, profile=True)
        state = c._new_state("async-tail")
        self.addCleanup(state.close)
        with patch.dict(os.environ, HISPARSE_WRITE_PIPELINE="2"):
            c._write_rows(state, 0, [0], c.kv_layers)
        self.addCleanup(c._write_pipeline.close)
        before = dict(state.pages)
        allow, other = Event(), Event()
        store = state.owner.store
        commit = store.commit

        def reverse(write):
            if write.op_id.endswith("kv0") and not allow.wait(5):
                raise TimeoutError("first layer not released")
            ref = commit(write)
            if write.op_id.endswith("kv1"):
                other.set()
            return ref

        with patch.object(store, "commit", side_effect=reverse), ThreadPoolExecutor(1) as worker:
            append = worker.submit(c._write_rows, state, 1, [1], c.kv_layers)
            try:
                self.assertTrue(other.wait(5))
                self.assertFalse(append.done())
                self.assertEqual(state.pages, before)
                self.assertEqual(state.length, 1)
            finally:
                allow.set()
            append.result(timeout=5)
        self.assertEqual(state.length, 2)
        for layer, tensor in c.kv_layers.items():
            ref = state.pages[layer, 0][1]
            with store.acquire_read(ref) as read:
                self.assertEqual(bytes(read.view), bytes(tensor[:2].flatten().tolist()))
        self.assertEqual(c.transfer.stats()["write_pipeline_pages"], 4)
        self.assertEqual(c.store.window_used, 0)

    def test_failed_private_layer_keeps_old_snapshot(self):
        c = self.c
        c.kv_layers[1] = c.kv_layers[0] + 10
        state = c._new_state("failed-tail")
        self.addCleanup(state.close)
        with patch.dict(os.environ, HISPARSE_WRITE_PIPELINE="2"):
            c._write_rows(state, 0, [0], c.kv_layers)
        self.addCleanup(c._write_pipeline.close)
        before = dict(state.pages)
        commit = state.owner.store.commit

        def fail(write):
            if write.op_id.endswith("kv1"):
                raise OSError("owner rejected write")
            return commit(write)

        with patch.object(state.owner.store, "commit", side_effect=fail), self.assertRaises(OSError):
            c._write_rows(state, 1, [1], c.kv_layers)
        self.assertEqual(state.pages, before)
        self.assertEqual(state.length, 1)
        self.assertEqual(c.store.window_used, 0)

    def test_decode_replaces_tail_with_prefetch_in_flight(self):
        from hisparse_onload.host_cache import HostPageCache

        cache = HostPageCache(32, pin_memory=False)
        self.addCleanup(cache.close)
        c = self.c
        c.transfer = PageTransfer(c.store, host_cache=cache, admission_hits=1, profile=True)
        state = c._new_state("decode")
        c._write_rows(state, 0, [0, 1, 2], c.kv_layers)
        history, tail = state.pages[0, 0][1], state.pages[0, 1][1]
        target = bytearray(6)
        state.transfer.gather(history, target, c.row_layout, c.row_layout, [(0, 0)])
        copying, allow, retiring = Event(), Event(), Event()
        copy, discard = cache._copy, state.transfer.discard_ref

        def blocked_copy(page, source):
            copying.set()
            if not allow.wait(5):
                raise TimeoutError("prefetch was not released")
            copy(page, source)

        def retire(ref, remove):
            retiring.set()
            discard(ref, remove)

        with (patch.object(cache, "_copy", side_effect=blocked_copy),
              patch.object(state.transfer, "discard_ref", side_effect=retire),
              ThreadPoolExecutor(1) as worker):
            self.assertEqual(state.transfer.prefetch([tail]), 1)
            self.assertTrue(copying.wait(5))
            append = worker.submit(c._write_rows, state, 3, [3], c.kv_layers)
            try:
                self.assertTrue(retiring.wait(5))
                self.assertFalse(append.done())
            finally:
                allow.set()
            append.result(timeout=5)

        self.assertEqual(state.length, 4)
        with self.assertRaises(KeyError):
            state.transfer.gather(tail, target, c.row_layout, c.row_layout, [(0, 0)])
        state.transfer.gather(history, target, c.row_layout, c.row_layout, [(0, 0)])
        self.assertEqual(state.transfer.stats().get("host_cache_hit_pages"), 1)
        successor = state.pages[0, 1][1]
        state.transfer.gather(successor, target, c.row_layout, c.row_layout, [(0, 0), (1, 1)])
        self.assertEqual(target, bytes(c.kv_layers[0][2:4].flatten().tolist()))
        state.close()

    def test_writer_keeps_private_rows_after_partial_retain(self):
        c, req = self.c, self.req(0)
        c.publish_finished_prefill(req)
        _, second = c.store.resolve(c._prefix_keys(req, 5))
        with self.fail_next_retain(second["index0"].key):
            c.admit_request_into_staging(req)
        self.addCleanup(c.release_request, req)
        state = c.requests[0]
        self.assertEqual(len(state.holds), 1)
        self.assertIs(state.pages[0, 0][0], c.transfer)
        self.assertIs(state.pages[0, 1][0], state.transfer)
        c._apply_plan([(0, 2, 9), (0, 3, 10)], 0)
        torch.testing.assert_close(c.kv_layers[0][9:11], c.kv_layers[0][2:4])

    def test_capacity_truncates_on_page_boundary(self):
        c = self.c
        c.admit_request_into_staging(self.req(0))
        c.token_to_kv_pool_allocator.available_size.return_value = 3
        b = self.req(1)
        c.restore_prefill_prefixes(SimpleNamespace(reqs=[b]))
        self.assertEqual(b.prefix_len, 2)

    def test_two_public_misses_share_one_native_get(self):
        c = self.c
        req = self.req(0)
        c.admit_request_into_staging(req)
        self.addCleanup(c.release_request, req)
        expected = c.kv_layers[0][[0, 3]].clone()
        with (
            patch.dict(os.environ, {"HISPARSE_BATCH_ACQUIRE": "1"}),
            patch.object(
                self.client,
                "get_read_only_buffers",
                wraps=self.client.get_read_only_buffers,
            ) as get,
        ):
            c._apply_plan([(0, 0, 9), (0, 3, 10)], 0)
        self.assertEqual([len(call.args[0]) for call in get.call_args_list], [2])
        torch.testing.assert_close(c.kv_layers[0][[9, 10]], expected)
        self.assertEqual(c.store.window_used, 0)

    def test_same_step_only_materializes_recorded_misses(self):
        c = self.c
        req = self.req(0)
        c.admit_request_into_staging(req)
        self.addCleanup(c.release_request, req)
        slots, lengths = torch.tensor([0]), torch.tensor([5])
        selected = torch.tensor([[1, 3]])
        hot = torch.tensor([[9, 10]], dtype=torch.int32)
        c.kv_layers[0][9].copy_(c.kv_layers[0][1])
        expected = c.kv_layers[0][[1, 3]].clone()
        c.kv_layers[0][10].fill_(255)
        c._miss_src.fill_(999)

        def plan(*args, record_plan):
            self.assertTrue(record_plan)
            if not torch.equal(c.kv_layers[0][10], expected[1]):
                c._miss_count[0] = 1
                c._miss_src[0, 0] = 3
                c._miss_dst[0, 0] = hot[0, 1]
            return hot

        with (
            patch.object(CPUKernel, "_run_swap_in_kernel", side_effect=plan),
            patch.object(c.store, "acquire_read", wraps=c.store.acquire_read) as reads,
        ):
            for _ in range(2):
                result = c.swap_in_selected_pages(slots, lengths, selected, 0)
                torch.testing.assert_close(c.kv_layers[0][result[0].long()], expected)
                self.assertEqual(reads.call_count, 1)

    def test_mixed_batch_routes_public_and_private_misses_by_request_id(self):
        c = self.c
        for slot, rid in enumerate(("alpha", "beta")):
            req = self.req(slot)
            req.rid = rid
            c.kv_layers[0][4].fill_(200 + slot)
            c.admit_request_into_staging(req)
            self.addCleanup(c.release_request, req)

        hot = torch.tensor([[9, 10], [11, 12]], dtype=torch.int32)
        selected = torch.tensor([[1, 4], [1, 4]])
        expected = c.kv_layers[0][selected].clone()

        def plan(slots, lengths, top, layer, *, record_plan):
            self.assertTrue(record_plan)
            c._miss_src.copy_(top)
            c._miss_dst.copy_(hot)
            c._miss_count.fill_(2)
            return hot

        with (
            patch.object(CPUKernel, "_run_swap_in_kernel", side_effect=plan),
            patch.object(
                self.client,
                "get_read_only_buffers",
                wraps=self.client.get_read_only_buffers,
            ) as reads,
            patch.object(
                PageTransfer, "gather", autospec=True, side_effect=PageTransfer.gather
            ) as gather,
        ):
            for slots, expected_ids in (
                ([0, 1], ["alpha", "beta"]),
                ([1, 0], ["beta", "alpha"]),
            ):
                gather.reset_mock()
                reads.reset_mock()
                c.kv_layers[0][9:13].fill_(255)
                result = c.swap_in_selected_pages(
                    torch.tensor(slots), torch.tensor([5, 5]), selected, 0
                )
                for row, slot in enumerate(slots):
                    expected[row, 1].fill_(200 + slot)
                torch.testing.assert_close(c.kv_layers[0][result.long()], expected)
                if c.transfer.scoped_reads:
                    self.assertEqual(reads.call_count, 1)
                    self.assertEqual(c.store.window_used, 0)
                    continue
                self.assertEqual(
                    [
                        (call.kwargs["request_id"], call.args[0] is c.transfer)
                        for call in gather.call_args_list
                    ],
                    [(rid, public) for rid in expected_ids for public in (True, False)],
                )

    def test_planned_failure_invalidates_residency(self):
        c = self.c
        c.admit_request_into_staging(self.req(0))
        with (
            patch.object(
                self.client,
                "get_read_only_buffers",
                side_effect=ValueError("truncated read"),
            ),
            self.assertRaisesRegex(ValueError, "truncated"),
        ):
            c.swap_in_selected_pages(
                torch.tensor([0]), torch.tensor([5]), torch.tensor([[2, 1]]), 0
            )
        self.assertEqual(
            c.req_device_buffer_tokens[0, 0, :4].tolist(), [-1, -1, 17, 17]
        )
        self.assertTrue((c.req_device_buffer_tokens[0, 1, :4] == 17).all())
        self.assertEqual(c.store.window_used, 0)

    @patch.dict(
        os.environ,
        HISPARSE_SCOPED_READS="1",
        HISPARSE_NATIVE_ROWS="required",
        HISPARSE_NATIVE_ROWS_MIN="1",
        HISPARSE_BATCH_SHARED_LAYERS="1",
    )
    def test_failed_native_read_blocks_attention_and_shared_follower(self):
        for indexed in (False, True):
            with self.subTest(indexed=indexed):
                self.setUp()
                c = self.c
                os.environ["HISPARSE_NATIVE_INDEX"] = "required" if indexed else "0"
                endpoint = GrantEndpoint()
                backend = fail_native_rows(endpoint, [(0, 0, 3, 1)], 12)
                c.store = self.sdk.HiSparseStore(
                    endpoint, 4096, native_read_mode="worker", integrity_mode="standard"
                )
                c.transfer = PageTransfer(c.store, profile=True)
                c.kv_layers[1] = c.kv_layers[0].clone() + 100
                c._prefetch_groups = {0: [1]}
                c._is_shared_index_layer = [False, True]
                state = c.requests[0] = c._new_state("failure")
                self.addCleanup(state.close)
                c._write_rows(state, 0, [0, 1], c.kv_layers)
                inputs = torch.tensor([0]), torch.tensor([2]), torch.tensor([[0, 1]])
                before = [kv.clone() for kv in c.kv_layers.values()]
                route = "indexed" if indexed else "native"
                with self.assertRaisesRegex(TimeoutError, route + " READ timed out"):
                    c.swap_in_selected_pages(*inputs, 0)
                with self.assertRaisesRegex(RuntimeError, "anchor did not complete"):
                    c.swap_in_selected_pages(*inputs, 1)
                self.assertEqual(
                    c.req_device_buffer_tokens[0, 0, :2].tolist(), [-1, -1]
                )
                for layer, old in enumerate(before):
                    torch.testing.assert_close(c.kv_layers[layer], old)
                self.assertEqual(c.store.window_used, 0)
                self.assertFalse(endpoint.calls)
                self.assertEqual(backend.ReadIndexedRows.call_count, int(indexed))
                self.assertEqual(
                    backend.PlanIndexedRows.return_value.release.call_count,
                    int(indexed),
                )
                self.assertEqual(endpoint.native_read_rows.call_count, int(not indexed))

    @patch.dict(
        os.environ, HISPARSE_BATCH_SHARED_LAYERS="1", HISPARSE_SGLANG_PLAN_BYTES="128"
    )
    def test_two_requests_and_shared_layers_use_one_read(self):
        self._check_layer_batches(1)

    @patch.dict(os.environ, HISPARSE_SGLANG_PLAN_BYTES="0")
    def test_native_rows_check_committed_length_before_publication(self):
        c = self.c
        c.transfer.native_rows = True
        c.transfer.native_rows_min = 2

        def submit(rows, targets, lookup, stream, *, layout):
            self.assertEqual(rows.dtype, np.int64)
            self.assertTrue(rows.flags.c_contiguous)
            self.assertEqual(len(targets), 1)
            raw, dst_layout = targets[0]
            self.assertEqual(layout, dst_layout)
            slot, first, target = rows[0].tolist()
            self.assertEqual((slot, target), (0, 9))
            page, offset = divmod(first, layout.page_rows)
            self.assertEqual(rows[1].tolist(), [0, first + 1, 10])
            tx, ref = lookup(0, slot, page, 3, offset + 1)
            self.assertEqual((tx, ref), c.requests[slot].pages[0, page])
            raw.view(-1, 3)[9:11].copy_(c.kv_layers[0][first : first + 2])
            return True

        c.transfer.try_native_rows = submit
        req = self.req(0)
        c.admit_request_into_staging(req)
        self.addCleanup(c.release_request, req)
        args = torch.tensor([0]), torch.tensor([5])
        c.swap_in_selected_pages(*args, torch.tensor([[2, 3]]), 0)
        torch.testing.assert_close(c.kv_layers[0][9:11], c.kv_layers[0][2:4])
        before = c.kv_layers[0].clone()
        with self.assertRaisesRegex(ValueError, "committed request rows"):
            c.swap_in_selected_pages(*args, torch.tensor([[4, 5]]), 0)
        torch.testing.assert_close(c.kv_layers[0], before)
        self.assertEqual(c.req_device_buffer_tokens[0, 0, :2].tolist(), [-1, -1])

    @patch.dict(
        os.environ,
        HISPARSE_BATCH_SHARED_LAYERS="auto",
        HISPARSE_LAYER_BATCH_BYTES="6",
        HISPARSE_SGLANG_PLAN_BYTES="128",
    )
    def test_auto_separates_large_group_then_combines_partial_miss(self):
        self._check_layer_batches(2)
        stats = self.c.transfer.stats()
        self.assertEqual(stats["read_layer_auto_join"], 1)
        self.assertEqual(stats["read_layer_auto_separate"], 1)

    @patch.dict(
        os.environ, HISPARSE_BATCH_SHARED_LAYERS="1", HISPARSE_SGLANG_PLAN_BYTES="128"
    )
    def test_shared_native_rows_preserve_request_slots_on_decline(self):
        plans = []

        def decline(rows, targets, lookup, stream, *, layout):
            self.assertEqual(len(targets), 2)
            plans.append(rows.tolist())
            for slot, source, _ in rows.tolist():
                for layer in range(2):
                    self.assertEqual(
                        lookup(layer, slot, 0, 1 << source, source),
                        self.c.requests[slot].pages[layer, 0],
                    )
            return False

        self._check_layer_batches(1, decline)
        self.assertEqual(plans, [[[1, 1, 9], [0, 0, 10]], [[0, 1, 10]]])

    @patch.dict(
        os.environ, HISPARSE_BATCH_SHARED_LAYERS="1", HISPARSE_SGLANG_PLAN_BYTES="128"
    )
    def test_native_index_selects_only_missed_requests_for_each_layer(self):
        seen = []

        def decline(rows, targets, lookup, stream, *, layout, indexes):
            seen.append([sorted(layer) for layer in indexes])
            for layer, table in enumerate(indexes):
                for slot, index in table.items():
                    self.assertEqual(index.updates, 1)
                    self.assertEqual(
                        index[0][:2], self.c.requests[slot].pages[layer, 0]
                    )
                    self.assertEqual(index[0][2], 3)
            return False

        self._check_layer_batches(1, decline, indexed=True)
        self.assertEqual(seen, [[[0, 1], [0, 1]], [[0], [0]]])

        looked_up = []

        class Requests(dict):
            def __getitem__(self, slot):
                looked_up.append(slot)
                return super().__getitem__(slot)

        c = self.c
        submit = c.transfer.try_native_rows = Mock(return_value=True)
        plan = np.array([[1, 0, 6], [0, 0, 7], [1, 1, 8], [0, 1, 9]], dtype=np.int64)
        c._page_source.gather(Requests(c.requests), plan, 0, (1,))
        self.assertCountEqual(looked_up, [0, 1])
        self.assertEqual(
            [sorted(layer) for layer in submit.call_args.kwargs["indexes"]],
            [[0, 1], [0, 1]],
        )

    @patch.dict(os.environ, HISPARSE_SCOPED_READS="1")
    def _check_layer_batches(self, cold_calls, probe=None, *, indexed=False):
        c = self.c
        endpoint = GrantEndpoint()
        c.store = self.sdk.HiSparseStore(
            endpoint, 4096, native_read_mode="worker", integrity_mode="standard"
        )
        c.transfer = PageTransfer(c.store, profile=True)
        if probe is not None:
            c.transfer.native_rows = True
            c.transfer.native_rows_min = 1
            c.transfer.try_native_rows = probe
        if indexed:
            index_fixture(c.transfer)
        c.kv_layers[1] = c.kv_layers[0].clone() + 100
        c._prefetch_groups = {0: [1]}
        c._is_shared_index_layer = [False, True]
        c.top_k_device_locs_buffer = c._miss_dst
        for slot in (0, 1):
            state = c.requests[slot] = c._new_state(str(slot))
            self.addCleanup(state.close)
            c._write_rows(state, 0, [2 * slot, 2 * slot + 1], c.kv_layers)

        counts = iter(([1, 1], [0, 0], [0, 1]))

        def plan(slots, lengths, top, layer, *, record_plan):
            c._miss_src[:, 0] = top[:, 0]
            c._miss_dst[:, 0] = torch.tensor([9, 10])
            c._miss_count.copy_(torch.tensor(next(counts)))
            return c._miss_dst

        inputs = torch.tensor([1, 0]), torch.tensor([2, 2]), torch.tensor([[1], [0]])
        with patch.object(CPUKernel, "_run_swap_in_kernel", side_effect=plan):
            c.swap_in_selected_pages(*inputs, 0)
            c.swap_in_selected_pages(*inputs, 1)
            self.assertEqual(len(endpoint.calls), cold_calls)
            self.assertEqual(
                sum(n for call in endpoint.calls for _, _, n in call[2]), 12
            )
            self.assertEqual(
                c.transfer.stats().get("read_scoped_multi_targets", 0),
                2 if cold_calls == 1 else 0,
            )
            for kv in c.kv_layers.values():
                torch.testing.assert_close(kv[9:11], kv[[3, 0]])
            c.swap_in_selected_pages(*inputs, 0)
            c.swap_in_selected_pages(*inputs, 1)
            self.assertEqual(len(endpoint.calls), cold_calls)
            slots, lengths, _ = inputs
            for layer in (0, 1):
                c.swap_in_selected_pages(
                    slots, lengths, torch.tensor([[1], [1]]), layer
                )
            for kv in c.kv_layers.values():
                torch.testing.assert_close(kv[9:11], kv[[3, 1]])
            self.assertEqual(endpoint.read_threads, [get_ident()] * (cold_calls + 1))
            self.assertEqual(sum(n for _, _, n in endpoint.calls[-1][2]), 6)
            self.assertEqual(c._page_source.snapshot.stats["packed_plans"], 3)
            self.assertEqual(c._page_source.snapshot.stats["packed_input_bytes"], 216)
            self.assertEqual(c.store.window_used, 0)

    def test_shared_layer_waits_for_whole_group(self):
        c = self.c
        c.kv_layers[1] = c.kv_layers[0].clone() + 100
        c.shards.add("kv1")
        c._prefetch_groups = {0: [1]}
        c._is_shared_index_layer = [False, True]
        c.top_k_device_locs_buffer = c._miss_dst
        c.admit_request_into_staging(self.req(0))
        inputs = torch.tensor([0]), torch.tensor([5]), torch.tensor([[0, 2]])
        with self.assertRaisesRegex(RuntimeError, "anchor did not complete"):
            c.swap_in_selected_pages(*inputs, 1)
        c.swap_in_selected_pages(*inputs, 0)
        dst = c.swap_in_selected_pages(*inputs, 1)
        self.assertTrue(
            torch.equal(c.kv_layers[1][dst[0].long()], c.kv_layers[1][[0, 2]])
        )
        with (
            patch.object(
                self.client, "get_read_only_buffers", side_effect=ValueError("bad data")
            ),
            self.assertRaisesRegex(ValueError, "bad data"),
        ):
            c.swap_in_selected_pages(*inputs, 0)
        with self.assertRaisesRegex(RuntimeError, "anchor did not complete"):
            c.swap_in_selected_pages(*inputs, 1)

    def test_invalid_destination_does_not_modify_an_earlier_hot_slot(self):
        c = self.c
        req = self.req(0)
        c.admit_request_into_staging(req)
        self.addCleanup(c.release_request, req)
        before = c.kv_layers[0].clone()
        for bad in (-1, len(before), 9):
            with self.assertRaisesRegex(ValueError, "hot slot"):
                c._apply_plan([(0, 0, 9), (0, 1, bad)], 0)
            self.assertTrue(torch.equal(c.kv_layers[0], before))

    def test_undrained_gather_blocks_release_and_slot_reuse(self):
        c = self.c
        req = self.req(0)
        c.admit_request_into_staging(req)
        inputs = torch.tensor([0]), torch.tensor([5]), torch.tensor([[2, 1]]), 0
        with (
            patch.object(
                Completion, "wait", side_effect=DrainError("no acknowledgement")
            ),
            self.assertRaisesRegex(DrainError, "no acknowledgement"),
        ):
            c.swap_in_selected_pages(*inputs)
        with self.assertRaisesRegex(RuntimeError, "restart this worker"):
            c.release_request(req)
        with self.assertRaisesRegex(RuntimeError, "restart this worker"):
            c.admit_request_into_staging(self.req(0))
        with self.assertRaisesRegex(RuntimeError, "restart this worker"):
            c.destroy()
        self.assertIn(0, c.requests)

    def test_undrained_close_preserves_shared_session(self):
        c = self.c
        state = c.requests[0] = c._new_state("pending")
        self.addCleanup(state.close)
        with patch.object(c._page_source, "close", side_effect=DrainError("pending")), patch.object(
            c.store, "release_native_reads", create=True
        ) as release:
            with self.assertRaises(DrainError):
                c.destroy()
            with self.assertRaisesRegex(RuntimeError, "restart this worker"):
                c.destroy()
            release.assert_not_called()
        self.assertIs(c.requests[0], state)

    def test_undrained_import_quarantines_worker(self):
        c = self.c
        a = self.req(0)
        c.admit_request_into_staging(a)
        with (
            patch.object(
                Completion, "wait", side_effect=DrainError("no device acknowledgement")
            ),
            self.assertRaisesRegex(DrainError, "no device acknowledgement"),
        ):
            c.restore_prefill_prefixes(SimpleNamespace(reqs=[self.req(1)]))
        c.token_to_kv_pool_allocator.free.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "restart this worker"):
            c.release_request(a)
        self.assertIn(0, c.requests)

    def handoff_peers(self, mode="copy"):
        source, client = self.c, self.client
        self.setUp()
        dest = self.c
        dest.store = self.sdk.HiSparseStore(client, 128)
        dest.transfer = fixture_transfer(dest.store)
        for peer in (source, dest):
            peer.handoff = self.coord.DataSystemPDHandoff(peer, "ab" * 32, mode=mode)
            peer.mem_pool_device.index_key_bytes_per_token = 1
            peer.mem_pool_host = SimpleNamespace(available_size=lambda: 2)
        return source, dest

    def adopted_peers(self):
        if self.sdk.__name__ == "hisparse_onload.page_store" and not hasattr(
            self.sdk.HiSparseStore, "publish_request"
        ):
            self.skipTest("set HS_NATIVE_SDK to the matching DataSystem checkout")
        return self.handoff_peers("adopt")

    def test_pd_index_tracks_cow_then_retires_before_slot_reuse(self):
        p, d = self.adopted_peers()
        index_fixture(d.transfer)
        a, b = self.req(0), self.req(1)
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        self.assertIsNone(p.publish_pd_snapshot(a))
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        state = d.requests[1]
        table = state.row_indexes[0]
        self.assertEqual({i: item[2] for i, item in table.items()}, {0: 3, 1: 3, 2: 1})
        self.assertEqual(table.updates, 3)
        self.assertIs(table[2][0], state.inherited)
        d._write_rows(state, 5, [0], d.kv_layers, decode=True)
        self.assertEqual(table.updates, 4)
        self.assertEqual(table[2], (*state.pages[0, 2], 3))
        self.assertIs(table[2][0], state.transfer)
        d.release_request(b)
        self.assertFalse(table)
        d.admit_request_into_staging(b)
        state = d.requests[1]
        current = state.row_indexes[0]
        self.assertIsNot(current, table)
        current.reject = True
        d._write_rows(state, 5, [0], d.kv_layers, decode=True)
        self.assertFalse(current)
        self.assertFalse(state.row_indexes)
        d.transfer.try_native_rows = Mock(return_value=False)
        d._apply_plan(np.array([[1, 5, 8]], dtype=np.int64), 0)
        self.assertNotIn("indexes", d.transfer.try_native_rows.call_args.kwargs)
        torch.testing.assert_close(d.kv_layers[0][8], d.kv_layers[0][0])
        d.release_request(b)

    def test_pd_adopt_mixed_history_with_cow_and_local_replica(self):
        p, d = self.adopted_peers()
        a, b = self.req(0), self.req(1)
        self.assertEqual(d.prepare_pd_receive(b, 5, allow_prefix=True), 2)
        self.assertIsNone(p.publish_pd_snapshot(a))
        offer = p.handoff.senders[p.handoff.key(a)]
        ref = offer.state.pages[0, 2][1]
        d.index_layers[0].fill_(155)
        d.kv_layers[0].fill_(244)
        kv = p.store._writer
        with patch.object(
            kv, "get_read_only_buffers", wraps=kv.get_read_only_buffers
        ) as data:
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        for call in data.call_args_list:
            self.assertNotIn(ref.key, call.args[0])
        self.assertEqual(d.index_layers[0][2].tolist(), [8, 155, 10, 155])
        self.assertTrue(torch.equal(d.index_layers[0][:2], p.index_layers[0][:2]))
        state = d.requests[1]
        self.assertEqual(state.pages[0, 2], (state.inherited, ref))
        self.assertIs(state.pages[0, 0][0], state.inherited)
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        self.assertEqual(kv.exist([ref.key]), [True])
        with (
            patch.object(d.store, "resolve", side_effect=AssertionError),
            patch.object(d.store, "claim_request", side_effect=AssertionError),
        ):
            d._apply_plan([(1, 4, 7), (1, 0, 8)], 0)
            self.assertTrue(torch.equal(d.kv_layers[0][7], p.kv_layers[0][4]))
            self.assertTrue(torch.equal(d.kv_layers[0][8], p.kv_layers[0][0]))
            d._write_rows(state, 5, [0], d.kv_layers, decode=True)
            d._apply_plan([(1, 4, 7), (1, 5, 8)], 0)
        self.assertEqual(state.length, 6)
        self.assertIs(state.pages[0, 2][0], state.transfer)
        self.assertTrue(torch.equal(d.kv_layers[0][7], p.kv_layers[0][4]))
        self.assertTrue(torch.equal(d.kv_layers[0][8], d.kv_layers[0][0]))
        self.assertEqual(kv.exist([ref.key]), [True])
        d.release_request(b)
        self.assertEqual(kv.exist([ref.key]), [False])
        self.assertFalse(any(kv.refcounts.values()))

    @patch.dict(
        os.environ, HISPARSE_PRIVATE_TAIL_BYTES="24", HISPARSE_ASYNC_SEAL_DEPTH="2"
    )
    def test_pd_adopt_decode_backup_and_sealing(self):
        p, d = self.adopted_peers()
        a, b = self.req(0), self.req(1)
        self.addCleanup(d._page_source.close)
        self.assertIsNone(p.publish_pd_snapshot(a))
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        state = d.requests[1]
        state.direct_ready = True
        d.req_to_host_pool = torch.full((2, 144), -1)
        d._set_logical_rows(1, 5)
        d.req_to_device_buffer[1, d.device_buffer_size] = 0

        def backup(seq):
            d._eager_backup_previous_token(
                None, None, torch.tensor([seq]), torch.tensor([1])
            )

        backup(6)
        self.assertEqual(state.length, 5)
        for pos in range(5, 133):
            d.kv_layers[0][0].fill_(pos)
            backup(pos + 2)
            self.assertEqual(state.length, pos + 1)
            self.assertEqual(d.req_to_host_pool[1, pos].item(), pos)
            d._apply_plan([(1, 4, 7), (1, pos, 8), (1, pos - 1, 9)], 0)
            self.assertTrue(torch.equal(d.kv_layers[0][7], p.kv_layers[0][4]))
            self.assertEqual(d.kv_layers[0][8].tolist(), [pos] * 3)
            if pos > 5:
                self.assertEqual(d.kv_layers[0][9].tolist(), [pos - 1] * 3)
        self.assertIsNotNone(state.seals)
        d.release_request(b)
        self.assertEqual(d.store.window_used, 0)
        self.assertEqual(d.transfer.tail_pool.used, 0)
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_cancel_or_racing_request(self):
        p, d = self.adopted_peers()
        a, b = self.req(0), self.req(1)
        self.assertIsNone(p.publish_pd_snapshot(a))
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        ticket = d.handoff.ticket(b)
        self.assertEqual(p.poll_pd_snapshot(a, True), "failed")
        self.assertIsNotNone(d.accept_pd_snapshot(b)[1])
        self.assertNotIn(1, d.requests)
        d.cancel_pd_receive(b)
        a.bootstrap_room += 1
        b.bootstrap_room += 1
        self.assertIsNone(p.publish_pd_snapshot(a))
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        other, nonce, _ = d.handoff.receivers[d.handoff.key(b)]
        self.assertNotEqual(ticket, other)
        d.store.claim_request(other, nonce)
        with self.assertRaises(self.sdk.CommitConflict):
            p.store.claim_request(other, nonce)
        self.assertEqual(p.poll_pd_snapshot(a, True), "pending")
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        p.handoff.senders[p.handoff.key(a)].last_check = 0
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        d.release_request(b)
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_aligned_no_ingress(self):
        for private in (True, False):
            self.setUp()
            p, d = self.adopted_peers()
            a, b = self.req(0), self.req(1)
            for req in (a, b):
                req.origin_input_ids = list(range(4))
                req.kv.kv_allocated_len = 4
                req.skip_radix_cache_insert = private
            d.mem_pool_host.available_size = lambda: 0
            self.assertEqual(d.prepare_pd_receive(b, 4, allow_prefix=True), 0)
            self.assertEqual(d.pd_prefix_tokens(b), 4)
            self.assertIsNone(p.publish_pd_snapshot(a))
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
            self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
            self.assertIsNotNone(d.requests[1].inherited)
            d.mem_pool_host.allocated_host_indices = lambda *args: torch.empty(0)
            d.req_to_host_pool_allocated_len = torch.zeros(2, dtype=torch.int64)
            d.admit_request_direct(b)
            self.assertEqual(d.req_to_host_pool[1, :4].tolist(), list(range(4)))
            d._apply_plan([(1, 3, 10)], 0)
            self.assertTrue(torch.equal(d.kv_layers[0][10], p.kv_layers[0][3]))
            d.release_request(b)

    @patch.dict(os.environ, HISPARSE_WRITE_PIPELINE="2")
    def test_pd_adopt_retry_interrupted_publication_and_cancel(self):
        p, _ = self.adopted_peers()
        self.addCleanup(p._page_source.close)
        a = self.req(0)
        a.skip_radix_cache_insert = True
        with patch.object(p.store, "publish_request", side_effect=OSError("offline")):
            self.assertIn("offline", p.publish_pd_snapshot(a))
        ticket = p.handoff.ticket(a)
        self.assertEqual(p.store.request_status(ticket), "missing")
        self.assertEqual(p.poll_pd_snapshot(a, True), "failed")
        self.assertEqual(p.store.request_status(ticket), "cancelled")
        self.assertFalse(p.handoff.senders)
        self.assertEqual(p.store.window_used, 0)

    def test_pd_adopt_rejects_slot_change_after_ack(self):
        p, d = self.adopted_peers()
        a, b = self.req(0), self.req(1)
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        self.assertIsNone(p.publish_pd_snapshot(a))
        key = d.handoff.key(b)
        ticket, nonce, _ = d.handoff.receivers[key]
        claim = d.store.claim_request(ticket, nonce)
        with patch.object(claim, "ack", side_effect=OSError("retry")):
            self.assertEqual(d.accept_pd_snapshot(b), (False, None))
        b.kv.req_pool_idx = 0
        self.assertIn("slot changed", d.accept_pd_snapshot(b)[1])
        self.assertFalse(d.requests)
        d.handoff.detached[key].retry_at = 0
        d.handoff.reap()
        self.assertFalse(d.handoff.detached)
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_invalid_metadata_never_publishes_slot(self):
        p, d = self.adopted_peers()
        a, b = self.req(0), self.req(1)
        self.assertIsNone(p.publish_pd_snapshot(a))
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        ticket, nonce, _ = d.handoff.receivers[d.handoff.key(b)]
        claim = d.store.claim_request(ticket, nonce)
        claim.metadata["sglang_dsa"]["last_page_rows"] = 2
        self.assertIn("metadata", d.accept_pd_snapshot(b)[1])
        self.assertNotIn(1, d.requests)
        self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_ack_lost_and_receiver_cancel(self):
        for cancel in (False, True):
            self.setUp()
            p, d = self.adopted_peers()
            a, b = self.req(0), self.req(1)
            self.assertIsNone(p.publish_pd_snapshot(a))
            d.prepare_pd_receive(b, 5, allow_prefix=True)
            key = d.handoff.key(b)
            ticket, nonce, _ = d.handoff.receivers[key]
            claim = d.store.claim_request(ticket, nonce)
            ref = claim.shards["2/kv0"]
            ack = claim.ack

            def lose_ack(ack=ack):
                ack()
                raise OSError("ack reply lost")

            with patch.object(claim, "ack", side_effect=lose_ack):
                self.assertEqual(d.accept_pd_snapshot(b), (False, None))
            self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
            self.assertNotIn(1, d.requests)
            d.handoff.receipts[key].retry_at = 0
            if cancel:
                d.cancel_pd_receive(b)
                d.handoff.reap()
                self.assertFalse(d.handoff.detached)
            else:
                self.assertEqual(d.accept_pd_snapshot(b), (True, None))
                d._apply_plan([(1, 4, 10)], 0)
                d.release_request(b)
            self.assertEqual(p.store._writer.exist([ref.key]), [False])
            self.assertFalse(any(p.store._writer.refcounts.values()))

    @patch.dict(os.environ, HISPARSE_READ_POLICY="exact", HISPARSE_SCOPED_READS="1")
    def test_pd_adopt_native_sparse_ranges(self):
        for mode in ("worker", "client"):
            self.setUp()
            p, d = self.adopted_peers()
            local, owner = GrantEndpoint(), GrantEndpoint()
            local.objects = owner.objects
            for peer in (p, d):
                peer.store = self.sdk.HiSparseStore(
                    local,
                    4096,
                    owner_client=owner,
                    native_read_mode=mode,
                    native_read_prebind="all" if peer is d else "lazy",
                    native_read_trusted=mode == "client",
                    integrity_mode="standard",
                )
                peer.transfer = PageTransfer(peer.store)
            a, b = self.req(0), self.req(1)
            for req in (a, b):
                req.origin_input_ids = list(range(9))
                req.kv.kv_allocated_len = 9
                req.skip_radix_cache_insert = True
            self.assertEqual(d.prepare_pd_receive(b, 9, allow_prefix=True), 2)
            self.assertIsNone(p.publish_pd_snapshot(a))
            endpoint = owner if mode == "client" else local
            endpoint.calls.clear()
            d.kv_layers[0].zero_()
            d.index_layers[0].zero_()
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
            self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
            self.assertTrue(torch.equal(d.index_layers[0][:4], p.index_layers[0][:4]))
            self.assertLessEqual(len(endpoint.calls), 2)
            self.assertEqual(
                sum(n for _, _, ranges in endpoint.calls for _, _, n in ranges), 18
            )
            endpoint.calls.clear()
            self.assertEqual(
                endpoint.prepared,
                [d.requests[1].pages[0, i][1].key for i in reversed(range(5))],
            )
            endpoint.unbound.clear()
            plan = [(1, i, 10 + i // 2) for i in (0, 2, 4, 8)]
            with (
                patch.object(owner, "get", side_effect=AssertionError),
                patch.object(local, "get", side_effect=AssertionError),
            ):
                for _ in range(128):
                    d._apply_plan(plan, 0)
            self.assertEqual(len(endpoint.calls), 128)
            self.assertFalse(endpoint.unbound)
            for sent, trusted, ranges in endpoint.calls:
                self.assertEqual((sent, trusted), (mode, mode == "client"))
                self.assertEqual([n for _, _, n in ranges], [3, 3, 3, 3])
            for _, pos, target in plan:
                self.assertTrue(
                    torch.equal(d.kv_layers[0][target], p.kv_layers[0][pos])
                )
            d._write_rows(d.requests[1], 9, [1], d.kv_layers, decode=True)
            endpoint.calls.clear()
            d._apply_plan(plan, 0)
            self.assertEqual(len(endpoint.calls), 1)
            self.assertEqual(sum(n for _, _, n in endpoint.calls[0][2]), 12)
            self.assertTrue(torch.equal(d.kv_layers[0][14], p.kv_layers[0][8]))
            d.release_request(b)
            self.assertFalse(endpoint.grants)

    @unittest.skipUnless(
        os.getenv("HISPARSE_DS_CONFIG"), "requires two real DS clients"
    )
    def test_pd_adopt_live_workers(self):
        p, d = self.adopted_peers()
        config = json.loads(Path(os.environ["HISPARSE_DS_CONFIG"]).read_text())
        config["namespace"] = f"sglang-pd-{uuid4().hex}"
        for peer in (p, d):
            params = dict(config)
            if peer is p:
                params["native_commit_bind"] = False
            peer.store = open_store(params, require_prefix_candidate=True)
            peer.transfer = PageTransfer(peer.store)
            self.addCleanup(peer.store.release_native_reads)
        a, b = self.req(0), self.req(1)
        a.skip_radix_cache_insert = b.skip_radix_cache_insert = True
        a.bootstrap_room = b.bootstrap_room = 1 + int(uuid4().hex[:8], 16)
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        self.assertIsNone(p.publish_pd_snapshot(a))
        d.index_layers[0].zero_()
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.addCleanup(d.release_request, b)
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        self.assertTrue(torch.equal(d.index_layers[0][:2], p.index_layers[0][:2]))
        d._write_rows(d.requests[1], 5, [0], d.kv_layers, decode=True)
        plan = [(1, i, i + 8) for i in (0, 2, 4, 5)]
        d._apply_plan(plan, 0)
        before = d.store.native_read_stats()
        for _ in range(128):
            d._apply_plan(plan, 0)
        after = d.store.native_read_stats()
        for _, pos, dst in plan:
            self.assertTrue(torch.equal(d.kv_layers[0][dst], p.kv_layers[0][pos % 5]))
        print(
            json.dumps(
                {"mode": d.store.native_read_mode, "before": before, "after": after}
            )
        )

    def test_pd_prebind_budget_and_lost_reply(self):
        for fail in (False, True):
            self.setUp()
            p, d = self.adopted_peers()
            endpoint = GrantEndpoint()
            for peer in (p, d):
                peer.store = self.sdk.HiSparseStore(
                    endpoint,
                    4096,
                    native_read_mode="client",
                    native_read_trusted=True,
                    native_read_prebind="prefetch",
                    native_read_prebind_bytes=6,
                    integrity_mode="standard",
                )
                peer.transfer = PageTransfer(peer.store)
            a, b = self.req(0), self.req(1)
            self.assertIsNone(p.publish_pd_snapshot(a))
            d.prepare_pd_receive(b, 5, allow_prefix=True)
            if fail:
                prepare = endpoint.prepare_native_reads

                def lost_reply(*args, **kwargs):
                    prepare(*args, **kwargs)
                    raise BufferError("lost prebind reply")

                with patch.object(endpoint, "prepare_native_reads", lost_reply):
                    self.assertIn("lost prebind reply", d.accept_pd_snapshot(b)[1])
                self.assertNotIn(1, d.requests)
                self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
            else:
                self.assertEqual(d.accept_pd_snapshot(b), (True, None))
                self.assertEqual(endpoint.prepared, [d.requests[1].pages[0, 2][1].key])
                self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
                d.release_request(b)
            self.assertTrue(endpoint.prepared)
            self.assertFalse(endpoint.grants)
            self.assertFalse(any(endpoint.refcounts.values()))

    def test_pd_adopt_live_workers_cold_and_seal(self):
        self._cold_and_seal(1)

    @unittest.skipIf(
        os.getenv("HISPARSE_DS_CONFIG"), "select extent_pages in the live configuration"
    )
    def test_pd_extent_cold_and_seal(self):
        for confirm, identity in ((False, False), (True, False), (True, True)):
            with (
                self.subTest(confirm=confirm, identity=identity),
                patch.dict(
                    os.environ,
                    HISPARSE_CONFIRM_CREATED=str(int(confirm)),
                    HISPARSE_SEAL_BORROW=str(int(confirm)),
                    HISPARSE_PRIVATE_DATA_RECEIPT="0",
                    HISPARSE_DECODE_IDENTITY=str(int(identity)),
                ),
            ):
                self.setUp()
                self._cold_and_seal(16, confirm=confirm)

    @unittest.skipIf(
        os.getenv("HISPARSE_DS_CONFIG"), "use HISPARSE_PD_COLD_KIND=parent"
    )
    def test_pd_extent_first_read_each_parent(self):
        self._cold_and_seal(3, "parent")

    def _cold_and_seal(self, extent_pages, cold_kind="page", *, confirm=None):
        p, d = self.adopted_peers()
        config = os.getenv("HISPARSE_DS_CONFIG")
        namespace = f"sg-pd-{uuid4().hex}"
        if confirm is not None:

            class ConfirmedEndpoint(GrantEndpoint, ConfirmedKVFixture):
                pass

            transport = ConfirmedEndpoint()
        else:
            transport = GrantEndpoint()
        if not config:
            env = patch.dict(
                os.environ,
                HISPARSE_READ_POLICY="exact",
                HISPARSE_SCOPED_READS="1",
                HISPARSE_MERGE_TAILS="1",
                HISPARSE_PRIVATE_TAIL_BYTES="1048576",
                HISPARSE_ASYNC_SEAL_DEPTH="2",
            )
            env.start()
            self.addCleanup(env.stop)
        rows, pages, steps = 64, 128, 128
        if config:
            settings = json.loads(Path(config).read_text())
            cold_kind = os.getenv("HISPARSE_PD_COLD_KIND", "page")
            extent_pages = settings.get("extent_pages", 1)
            if (
                cold_kind == "parent"
                and settings["window_bytes"] < extent_pages * rows * 584
            ):
                raise ValueError("parent sweep needs a full extent in the write window")
        if cold_kind not in ("page", "parent") or not 1 <= extent_pages <= 128:
            raise ValueError(
                "cold tests require page or parent and 1..128 pages per extent"
            )
        if cold_kind == "parent":
            pages *= extent_pages
        length = pages * rows
        for peer in (p, d):
            if config:
                params = json.loads(Path(config).read_text())
                params.update(namespace=namespace, profile=True)
                if peer is p:
                    params["native_commit_bind"] = False
                peer.store = open_store(params, require_prefix_candidate=True)
            else:
                peer.store = self.sdk.HiSparseStore(
                    transport,
                    8 << 20,
                    native_read_mode="client",
                    native_read_trusted=True,
                    native_read_prebind="all",
                    native_commit_bind=peer is d,
                    extent_pages=extent_pages,
                    integrity_mode="standard",
                    profile=True,
                )
            peer.transfer = PageTransfer(peer.store, profile=True)
            peer.page_size = rows
            peer.item_size_bytes = 584
            peer.row_layout = RowLayout.linear(rows, 584)
            peer.mem_pool_device.index_key_bytes_per_token = 128
            peer.req_to_token_pool.req_to_token = torch.arange(length).expand(2, -1)
            peer.req_to_host_pool = torch.full(
                (2, length + steps), -1, dtype=torch.int64
            )
            n = length if peer is p else rows
            values = torch.arange(n).remainder(251).to(torch.uint8)
            peer.kv_layers = {0: values[:, None].expand(-1, 584).contiguous()}
            peer.index_layers = {
                0: torch.full(
                    (pages, rows * 132), 17 if peer is p else 0, dtype=torch.uint8
                )
            }
            if peer is p:
                peer.index_layers[0][:, 0] = torch.arange(pages).remainder(251)
            self.addCleanup(peer.store.release_native_reads)
            self.addCleanup(peer._page_source.close)

        a, b = self.req(0), self.req(1)
        for req in (a, b):
            req.origin_input_ids = list(range(length))
            req.extend_end = req.kv.kv_allocated_len = length
            req.skip_radix_cache_insert = True
        a.bootstrap_room = b.bootstrap_room = 1 + int(uuid4().hex[:8], 16)
        self.assertEqual(d.prepare_pd_receive(b, length, allow_prefix=True), 0)
        started = perf_counter_ns()
        self.assertIsNone(p.publish_pd_snapshot(a))
        published = perf_counter_ns()
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        accepted = perf_counter_ns()
        self.addCleanup(lambda: d.release_request(b) if 1 in d.requests else None)
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        history = d.requests[1].pages
        parents = {getattr(ref, "parent", ref).key for _, ref in history.values()}
        width = min(
            getattr(p.store, "extent_pages", 1),
            min(64 << 20, p.store.window_bytes) // (584 * rows),
        )
        self.assertEqual(len(parents), (pages + width - 1) // width)
        self.assertTrue(torch.equal(d.index_layers[0], p.index_layers[0]))
        before = d.store.native_read_stats()
        transport.unbound.clear()
        transport.calls.clear()
        for i in range(steps):
            q = (i * 37) % steps
            if cold_kind == "parent":
                q = q * extent_pages + i % extent_pages
            old = q * rows + i % rows
            latest = length + i
            d.kv_layers[0][0].fill_(i)
            d._write_rows(d.requests[1], latest, [0], d.kv_layers, decode=True)
            if (i + 1) % rows == 0:
                d._write_pipeline.seals.poll(drain=True)
            plan = [(1, old, 1), (1, latest, 2)]
            if i:
                plan.append((1, 0, 3))
            d._apply_plan(np.asarray(plan, dtype=np.int64), 0)
            if i:
                self.assertTrue(torch.equal(d.kv_layers[0][3], p.kv_layers[0][0]))
            self.assertTrue(torch.equal(d.kv_layers[0][1], p.kv_layers[0][old]))
            self.assertTrue(torch.equal(d.kv_layers[0][2], d.kv_layers[0][0]))
        after = d.store.native_read_stats()
        d.release_request(b)
        if os.getenv("HISPARSE_NATIVE_INDEX") == "required":
            stats = d.store.profile_snapshot()
            self.assertEqual(stats.get("read_index_batches", 0), steps)
            self.assertFalse(stats.get("read_index_declines", 0))
            if d.transfer.merge_tails:
                remote_rows = steps + (steps - 1) + steps // rows
                self.assertEqual(stats["read_index_bytes"], remote_rows * 584)
        if config:
            store = d.store
            released = store.native_read_stats()
            print(
                json.dumps(
                    {
                        "mode": store.native_read_mode,
                        "cold_kind": cold_kind,
                        "logical_pages": pages,
                        "history_objects": len(parents),
                        "extent_pages": extent_pages,
                        "request_index_format": p.store.request_index_format,
                        "publish_pd_snapshot_ns": published - started,
                        "accept_pd_snapshot_ns": accepted - published,
                        "prefill_sdk": p.store.profile_snapshot(),
                        "prefill_transfer": p.transfer.stats(),
                        "decode_transfer": d.transfer.stats(),
                        "admitted": before,
                        "decoded": after,
                        "released": released,
                        "sdk": store.profile_snapshot(),
                    }
                )
            )
            if store.native_read_prebind == "all":
                self.assertEqual(released["grant_sets"], 0)
                self.assertEqual(
                    store.profile_snapshot()["read_prebind_keys"], len(parents)
                )
                if store.native_commit_bind and d.transfer.tail_pool is not None:
                    self.assertEqual(after["commit_bind_installed"], steps // rows)
                    for name in ("binds", "rpc_calls"):
                        self.assertEqual(after.get(name, 0), before.get(name, 0), name)
        else:
            self.assertEqual(len(transport.calls), steps)
            intervals = sum(len(batch) for _, _, batch in transport.calls)
            self.assertEqual(intervals, 2 * steps + 1)
            self.assertCountEqual(transport.prepared, parents)
            self.assertEqual(len(transport.committed), steps // rows)
            self.assertFalse(transport.unbound)
            self.assertFalse(transport.grants)
            if confirm is not None:
                prefill = p.store.profile_snapshot()
                expected = length * (584 + 132)
                if confirm:
                    identity = os.getenv("HISPARSE_DECODE_IDENTITY") == "1"
                    self.assertEqual(prefill["write_data_created_bytes"], expected)
                    self.assertEqual(prefill.get("write_confirm_bytes", 0), 0)
                    self.assertFalse(prefill.get("write_decode_identity_keys", 0))
                    decode = d.store.profile_snapshot()
                    self.assertEqual(decode["write_data_created_bytes"], steps * 584)
                    self.assertEqual(
                        decode.get("write_decode_identity_keys", 0),
                        steps // rows if identity else 0,
                    )
                    self.assertEqual(
                        d.transfer.stats()["seal_borrowed_bytes"], steps * 584
                    )
                else:
                    self.assertEqual(prefill["write_confirm_bytes"], expected)
                    self.assertEqual(d.transfer.stats()["seal_copy_bytes"], steps * 584)

    @patch.dict(os.environ, HISPARSE_READ_POLICY="exact", HISPARSE_SCOPED_READS="1")
    def test_pd_extent_private_suffix_and_public_prefix(self):
        for mode, fmt in product(("client", "worker"), ("compact", "hsp3")):
            self.setUp()
            p, d = self.adopted_peers()
            endpoint = GrantEndpoint()
            for peer in (p, d):
                peer.store = self.sdk.HiSparseStore(
                    endpoint,
                    4096,
                    extent_pages=3,
                    request_index_format=fmt if peer is p else "compact",
                    native_read_mode=mode,
                    native_read_trusted=mode == "client",
                    integrity_mode="standard",
                    native_read_prebind="all" if peer is d else "lazy",
                )
                peer.transfer = PageTransfer(peer.store)
            a, b = self.req(0), self.req(1)
            for req in (a, b):
                req.origin_input_ids = list(range(9))
                req.kv.kv_allocated_len = 9
            keys = p._prefix_keys(a, 9)
            prefix = p._new_state("prefix")
            p._write_rows(
                prefix, 0, [0, 1], p.kv_layers, keys=keys[:1], logical_rows=[0, 1]
            )
            prefix.close()
            self.assertEqual(d.prepare_pd_receive(b, 9, allow_prefix=True), 2)
            self.assertIsNone(p.publish_pd_snapshot(a))
            offer = p.handoff.senders[p.handoff.key(a)]
            self.assertEqual(len(offer.state.holds), 1)
            refs = [offer.state.pages[0, i][1] for i in range(5)]
            self.assertIsInstance(refs[0], self.sdk.ObjectRef)
            self.assertIsInstance(refs[4], self.sdk.ObjectRef)
            parent = refs[1].parent
            self.assertEqual([r.parent for r in refs[1:4]], [parent] * 3)
            self.assertEqual([r.offset for r in refs[1:4]], [0, 6, 12])
            self.assertTrue(parent.digest and refs[0].digest and refs[4].digest)
            for ref in refs[1:4]:
                self.assertEqual(ref.digest is None, fmt == "compact")
            magic = b"HSP4" if fmt == "compact" else b"HSP3"
            self.assertTrue(any(v.startswith(magic) for v in endpoint.objects.values()))
            self.assertTrue(all(ref is None for ref in p.store.resolve(keys[1:])))
            d.index_layers[0].zero_()
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
            self.assertTrue(torch.equal(d.index_layers[0][:4], p.index_layers[0][:4]))
            self.assertEqual([d.requests[1].pages[0, i][1] for i in range(5)], refs)
            self.assertEqual(endpoint.prepared, [refs[4].key, parent.key, refs[0].key])
            endpoint.calls.clear()
            endpoint.unbound.clear()
            d._apply_plan([(1, 3, 10), (1, 6, 11)], 0)
            self.assertTrue(torch.equal(d.kv_layers[0][10:12], p.kv_layers[0][[3, 6]]))
            self.assertEqual(
                sorted(span for _, _, ranges in endpoint.calls for span in ranges),
                [(parent.key, 3, 3), (parent.key, 12, 3)],
            )
            self.assertFalse(endpoint.unbound)
            d.release_request(b)
            self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
            self.assertNotIn(parent.key, endpoint.objects)
            self.assertIn(refs[0].key, endpoint.objects)
            self.assertFalse(endpoint.grants)
            self.assertFalse(any(endpoint.refcounts.values()))

    def test_pd_extent_failed_index_import_discards_staged_pages(self):
        p, d = self.adopted_peers()
        for peer in (p, d):
            peer.store = self.sdk.HiSparseStore(self.client, 4096, extent_pages=2)
            peer.transfer = PageTransfer(peer.store)
        a, b = self.req(0), self.req(1)
        a.skip_radix_cache_insert = b.skip_radix_cache_insert = True
        self.assertEqual(d.prepare_pd_receive(b, 5, allow_prefix=True), 2)
        self.assertIsNone(p.publish_pd_snapshot(a))
        parent = p.handoff.senders[p.handoff.key(a)].state.pages[0, 0][1].parent
        with patch.object(PageTransfer, "gather_batch", side_effect=OSError("indexer")):
            done, error = d.accept_pd_snapshot(b)
        self.assertTrue(done)
        self.assertIn("indexer", error)
        self.assertNotIn(1, d.requests)
        self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
        self.assertNotIn(parent.key, self.client.objects)
        self.assertFalse(any(self.client.refcounts.values()))

    def test_pd_extent_failed_indexer_aborts_publication(self):
        p, _ = self.adopted_peers()
        p.store = self.sdk.HiSparseStore(self.client, 4096, extent_pages=2)
        p.transfer = PageTransfer(p.store)
        req = self.req(0)
        req.skip_radix_cache_insert = True
        original = PageTransfer.write_extent
        payloads = []

        def fail_indexer(transfer, name, *args, **kwargs):
            if "/index" in name:
                raise OSError("indexer unavailable")
            slices = original(transfer, name, *args, **kwargs)
            payloads.append(slices[0].parent.key)
            return slices

        with patch.object(PageTransfer, "write_extent", fail_indexer):
            self.assertIn("indexer unavailable", p.publish_pd_snapshot(req))
        self.assertEqual(len(payloads), 1)
        self.assertEqual(self.client.exist(payloads), [False])
        self.assertFalse(p.handoff.senders)
        self.assertEqual(p.store.request_status(p.handoff.ticket(req)), "missing")

    def test_pd_private_tail_ack_and_destination_writer(self):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        self.assertEqual(d.prepare_pd_receive(b, 5, allow_prefix=True), 2)
        self.assertEqual(d.pd_prefix_tokens(b), 4)
        ticket = d.handoff.ticket(b)
        self.assertEqual(ticket, p.handoff.ticket(a))
        self.assertIsNone(p.publish_pd_snapshot(a))
        self.assertIsNone(p.publish_pd_snapshot(a))
        offer = next(iter(p.handoff.senders.values()))
        private = offer.state.pages[0, 2][1]
        with self.assertRaises((RuntimeError, BufferError, ValueError)):
            offer.state.owner.put("late", b"incorrect")
        self.assertEqual(p.poll_pd_snapshot(a, False), "pending")
        d.kv_layers[0].fill_(234)
        d.index_layers[0].fill_(155)
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(d.index_layers[0][2].tolist(), [8, 155, 10, 155])
        self.assertTrue(torch.equal(d.index_layers[0][:2], p.index_layers[0][:2]))
        self.assertEqual(d.store.handoff_status(ticket), "acked")
        offer.last_check = 0
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        self.assertEqual(p.poll_pd_snapshot(a, False), "native")
        self.assertFalse(p.store._writer.exist([private.key])[0])
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        d._write_rows(d.requests[1], 5, [0], d.kv_layers)
        d._apply_plan([(1, 4, 7), (1, 5, 8)], 0)
        self.assertTrue(torch.equal(d.kv_layers[0][7], p.kv_layers[0][4]))
        self.assertTrue(torch.equal(d.kv_layers[0][8], d.kv_layers[0][0]))
        d.release_request(b)
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_room_cancel_and_stale_claim(self):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        self.assertEqual(d.prepare_pd_receive(b, 5, allow_prefix=True), 2)
        d.cancel_pd_receive(b)
        self.assertIsNone(p.publish_pd_snapshot(a))
        self.assertEqual(p.poll_pd_snapshot(a, True), "failed")
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        self.assertIsNotNone(d.accept_pd_snapshot(b)[1])
        self.assertNotIn(1, d.requests)
        d.cancel_pd_receive(b)
        self.assertIsNotNone(p.publish_pd_snapshot(a))
        self.assertFalse(p.handoff.senders)
        a.bootstrap_room += 1
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        self.assertIsNone(p.publish_pd_snapshot(a))
        self.assertIsNotNone(d.accept_pd_snapshot(b)[1])
        b.bootstrap_room = a.bootstrap_room
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")

    def test_pd_claim_blocks_cancel_and_rejects_competing_decode(self):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        p.publish_pd_snapshot(a)
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        ticket, nonce, _ = d.handoff.receivers[d.handoff.key(b)]
        claim = d.store.claim_handoff(ticket, nonce)
        self.assertEqual(p.poll_pd_snapshot(a, True), "pending")
        with self.assertRaises(self.sdk.CommitConflict):
            p.store.claim_handoff(ticket, "wrong-receiver")
        claim.abort()
        next(iter(p.handoff.senders.values())).last_check = 0
        self.assertEqual(p.poll_pd_snapshot(a, True), "failed")
        d.cancel_pd_receive(b)
        with self.assertRaises(self.sdk.CommitConflict):
            claim.ack()
        self.assertEqual(d.store.handoff_status(ticket), "aborted")

    def test_pd_cold_private_prompt_with_one_page_ingress_and_lost_ack(self):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        for req in (a, b):
            req.skip_radix_cache_insert = True
            req.origin_input_ids = array("q", range(9))
            req.kv.kv_allocated_len = 9
        self.assertEqual(d.prepare_pd_receive(b, 9, allow_prefix=True), 2)
        self.assertEqual(d.pd_prefix_tokens(b), 8)
        self.assertIsNone(p.publish_pd_snapshot(a))
        ticket, nonce, _ = d.handoff.receivers[d.handoff.key(b)]
        claim = d.store.claim_handoff(ticket, nonce)
        self.assertFalse(claim.metadata["public"])
        self.assertEqual(len(claim.shards), 10)
        real_ack = claim.ack

        attempts = 0

        def ack_with_one_lost_response():
            nonlocal attempts
            attempts += 1
            real_ack()
            if attempts == 1:
                raise OSError("lost response after commit")

        with patch.object(claim, "ack", side_effect=ack_with_one_lost_response):
            self.assertEqual(d.accept_pd_snapshot(b), (False, None))
            self.assertNotIn(b.kv.req_pool_idx, d.requests)
            d.handoff.receipts[d.handoff.key(b)].retry_at = 0
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(attempts, 2)
        d._apply_plan([(1, 7, 9), (1, 8, 10)], 0)
        self.assertTrue(torch.equal(d.kv_layers[0][9:11], p.kv_layers[0][7:9]))
        offer = next(iter(p.handoff.senders.values()))
        with patch.object(
            p.store, "handoff_status", side_effect=OSError("offline")
        ) as status:
            self.assertEqual(p.poll_pd_snapshot(a, False), "pending")
            self.assertEqual(p.poll_pd_snapshot(a, False), "pending")
            self.assertEqual(status.call_count, 1)
        offer.last_check = 0
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        d.release_request(b)

    def test_pd_cancel_during_unconfirmed_ack_retires_on_later_tick(self):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        p.publish_pd_snapshot(a)
        d.prepare_pd_receive(b, 5, allow_prefix=True)
        key = d.handoff.key(b)
        ticket, nonce, _ = d.handoff.receivers[key]
        claim = d.store.claim_handoff(ticket, nonce)
        with patch.object(claim, "ack", side_effect=OSError("partition")):
            for _ in range(3):
                if key in d.handoff.receipts:
                    d.handoff.receipts[key].retry_at = 0
                self.assertEqual(d.accept_pd_snapshot(b), (False, None))
            d.cancel_pd_receive(b)
            self.assertFalse(d.requests)
            d.handoff.detached[key].retry_at = 0
            d.handoff.reap()
            self.assertTrue(d.handoff.detached)
        self.assertEqual(p.poll_pd_snapshot(a, True), "pending")
        d.handoff.detached[key].retry_at = 0
        d.handoff.reap()
        self.assertFalse(d.handoff.detached)
        self.assertFalse(d.requests)
        next(iter(p.handoff.senders.values())).last_check = 0
        self.assertEqual(p.poll_pd_snapshot(a, True), "acked")
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_releases_physical_ingress_after_copy(self):
        c = self.c
        c.req_to_host_pool[0, :6] = torch.arange(6) + 4
        c.req_to_host_pool_allocated_len = torch.tensor([6, 0])
        c.mem_pool_host = Mock()
        c.mem_pool_host.kv_buffer = {0: c.kv_layers[0].clone()}
        c.mem_pool_host.allocated_host_indices.side_effect = lambda table, slot, n: (
            table[slot, :n].clone()
        )
        c.admit_request_direct(self.req(0))
        self.assertEqual(c.preload_rows.tolist(), [4, 5, 6, 7, 8])
        self.assertEqual(c.req_to_host_pool[0, :5].tolist(), list(range(5)))
        self.assertEqual(
            c.mem_pool_host.free.call_args.args[0].tolist(), list(range(4, 10))
        )
        self.assertEqual(c.req_to_host_pool_allocated_len.tolist(), [0, 0])
        c._apply_plan([(0, 3, 11)], 0)
        self.assertTrue(
            torch.equal(c.kv_layers[0][11], c.mem_pool_host.kv_buffer[0][7])
        )

    def test_pd_handoff_with_one_page_of_ingress(self):
        c = self.c
        c.publish_finished_prefill(self.req(0))
        req = self.req(1)
        c.mem_pool_host = Mock()
        c.mem_pool_host.available_size.return_value = 2
        c.mem_pool_host.kv_buffer = {
            0: torch.tensor([[91, 92, 93], [98, 99, 100]], dtype=torch.uint8)
        }
        c.mem_pool_host.allocated_host_indices.side_effect = lambda table, slot, n: (
            table[slot, :n].clone()
        )
        c.req_to_host_pool_allocated_len = torch.tensor([0, 2])
        c.req_to_token_pool.req_to_token = torch.arange(16).repeat(2, 1)
        c.req_to_token_pool.req_to_token[1, :5] = torch.arange(6, 11)
        expected_index = c.index_layers[0][:2].clone()
        self.assertEqual(c.prepare_pd_receive(req, 5, allow_prefix=True), 2)
        self.assertEqual(c.pd_prefix_tokens(req), 4)
        c.req_to_host_pool[1, :2] = torch.arange(2)
        c.admit_request_direct(req)
        self.assertTrue(torch.equal(c.index_layers[0][3:5], expected_index))
        c._apply_plan([(1, 0, 11), (1, 4, 12)], 0)
        self.assertTrue(torch.equal(c.kv_layers[0][11], c.kv_layers[0][0]))
        self.assertEqual(c.kv_layers[0][12].tolist(), [91, 92, 93])
        self.assertEqual(c.mem_pool_host.free.call_args.args[0].tolist(), [0, 1])
        self.assertEqual(c.pd_prefix_tokens(req), 0)
        c.release_request(req)
        self.assertFalse(any(self.client.refcounts.values()))

    def test_pd_pressure_and_abort_release_prefix(self):
        c = self.c
        c.publish_finished_prefill(self.req(0))
        req = self.req(1)
        c.mem_pool_host = Mock()
        c.mem_pool_host.available_size.return_value = 0
        self.assertEqual(c.prepare_pd_receive(req, 5, allow_prefix=True), 2)
        self.assertEqual(c.pd_prefix_tokens(req), 0)
        self.assertFalse(any(self.client.refcounts.values()))
        c.mem_pool_host.available_size.return_value = 2
        c.prepare_pd_receive(req, 5, allow_prefix=True)
        c.cancel_pd_receive(req)
        self.assertFalse(any(self.client.refcounts.values()))
        self.assertEqual(c.prepare_pd_receive(req, 5, allow_prefix=False), 6)

    def test_hicache_sidecar_and_prefix(self):
        cache = self.cache
        cfg = cache.HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="synthetic",
            extra_config={"datasystem": {}, "compatibility_id": "m1"},
        )
        with patch.object(self.plugin, "open_store", return_value=self.c.store):
            plugin = self.plugin.DataSystemStorage(cfg)
            with self.assertRaisesRegex(ValueError, "rank-local whole-page"):
                self.plugin.DataSystemStorage(replace(cfg, unified_pool_plans={}))
        page = torch.arange(3, dtype=torch.uint8)
        self.assertTrue(plugin.batch_set(["a", "b", "c"], [page, page, page]))
        plugin.set(plugin._log_key(cache.PoolName.INDEXER, "a"), page)
        plugin.set(plugin._log_key(cache.PoolName.INDEXER, "c"), page)
        transfer = SimpleNamespace(
            name=cache.PoolName.INDEXER, hit_policy=cache.PoolHitPolicy.ALL_PAGES
        )
        self.assertEqual(
            plugin.batch_exists_v2(["a", "b", "c"], [transfer]).kv_hit_pages, 1
        )
        self.assertTrue(torch.equal(plugin.batch_get(["a"])[0], page))
        self.assertIsNone(plugin.get("a", torch.empty(2, dtype=torch.uint8)))

    def test_hicache_v2_restores_scattered_pool_offsets(self):
        cache = self.cache
        cfg = cache.HiCacheStorageConfig(
            0,
            1,
            0,
            1,
            0,
            1,
            True,
            False,
            True,
            "synthetic",
            extra_config={"datasystem": {}, "compatibility_id": "m1"},
        )
        with patch.object(self.plugin, "open_store", return_value=self.c.store):
            plugin = self.plugin.DataSystemStorage(cfg)

        class Pool:
            page_size = 2

            def __init__(self, offset):
                self.data = torch.arange(12, dtype=torch.uint8).reshape(4, 3) + offset

            def get_data_page(self, index, flat=True):
                return self.data[index]

            def get_dummy_flat_data_page(self):
                return torch.zeros(3, dtype=torch.uint8)

            def set_from_flat_data_page(self, index, data):
                self.data[index].copy_(data)

        transfers = []
        for i, name in enumerate((cache.PoolName.KV, cache.PoolName.INDEXER)):
            pool = Pool(i * 24)
            plugin.register_mem_host_pool_v2(pool, name)
            transfers.append(
                SimpleNamespace(
                    name=name, keys=["a", "b"], host_indices=torch.tensor([2, 3, 0, 1])
                )
            )
        expected = {t.name: [True, True] for t in transfers}
        self.assertEqual(plugin.batch_set_v2(transfers), expected)
        for t in transfers:
            t.host_indices = torch.tensor([0, 1, 2, 3])
        self.assertEqual(plugin.batch_get_v2(transfers), expected)
        self.assertEqual(
            plugin.registered_pools[cache.PoolName.KV].data[0].tolist(), [6, 7, 8]
        )
        self.assertEqual(
            plugin.registered_pools[cache.PoolName.INDEXER].data[2].tolist(),
            [24, 25, 26],
        )


if __name__ == "__main__":
    unittest.main()
