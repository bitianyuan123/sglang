"""CPU coordinator tests. HISPARSE_DS_CONFIG selects real workers for the prefill/decode loop."""

import importlib.util
import json
import os
import sys
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import torch
from hisparse_onload import DrainError, PageTransfer, RowLayout, open_store
from hisparse_onload.testing import NativeKVFixture, load_test_sdk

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


def cpu_modules():
    if os.environ.get("HISPARSE_DS_CONFIG"):
        from yr.datasystem import hisparse as sdk
    else:
        sdk = load_test_sdk()
    with patch.dict(sys.modules, {"yr.datasystem.hisparse": sdk}):
        handoff = load(
            "cpu_datasystem_pd", SRT / "managers/hisparse_datasystem_handoff.py"
        )
    names = {
        "sglang.srt.managers.hisparse_datasystem_handoff": handoff,
        "yr.datasystem.hisparse": sdk,
        "sglang.srt.managers.hisparse_coordinator": SimpleNamespace(
            HiSparseCoordinator=CPUKernel,
            HiSparseAct=lambda *args: args,
            device_module=SimpleNamespace(Event=Mock),
            move=lambda acts, dest: dest.extend(acts),
        ),
        "sglang.srt.mem_cache.hisparse_memory_pool": SimpleNamespace(
            HiSparseDSATokenToKVPool=object
        ),
        "sglang.srt.runtime_context": SimpleNamespace(get_parallel=Mock()),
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
        c.transfer = PageTransfer(store)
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
            for options in ({}, {"compatibility_id": "v1"}):
                with self.assertRaisesRegex(RuntimeError, "connect"):
                    c.DataSystemCoordinator(datasystem=options, **args)
                connect.assert_called_with({}, require_prefix_candidate=bool(options))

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
    def test_private_sealing_never_applies_to_pd_or_prefill(self):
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
        drain = c._write_pipeline.seals.drain

        def delayed(lease):
            if not allow.wait(5):
                raise TimeoutError("commit not released")
            return commit(lease)

        def on_drain():
            draining.set()
            drain()

        with (patch.object(store, "commit", side_effect=delayed),
              patch.object(c._write_pipeline.seals, "drain", side_effect=on_drain),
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
                PageTransfer, "gather", autospec=True, side_effect=PageTransfer.gather
            ) as gather,
        ):
            for slots, expected_ids in (
                ([0, 1], ["alpha", "beta"]),
                ([1, 0], ["beta", "alpha"]),
            ):
                gather.reset_mock()
                c.kv_layers[0][9:13].fill_(255)
                result = c.swap_in_selected_pages(
                    torch.tensor(slots), torch.tensor([5, 5]), selected, 0
                )
                torch.testing.assert_close(c.kv_layers[0][result.long()], expected)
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
        c.transfer.gather_batch = Mock(side_effect=ValueError("truncated read"))
        with self.assertRaisesRegex(ValueError, "truncated"):
            c.swap_in_selected_pages(
                torch.tensor([0]), torch.tensor([5]), torch.tensor([[2, 1]]), 0
            )
        self.assertEqual(
            c.req_device_buffer_tokens[0, 0, :4].tolist(), [-1, -1, 17, 17]
        )
        self.assertTrue((c.req_device_buffer_tokens[0, 1, :4] == 17).all())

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
        c.transfer.gather_batch = Mock(side_effect=ValueError("bad data"))
        with self.assertRaises(ValueError):
            c.swap_in_selected_pages(*inputs, 0)
        with self.assertRaisesRegex(RuntimeError, "anchor did not complete"):
            c.swap_in_selected_pages(*inputs, 1)

    def test_undrained_gather_blocks_release_and_slot_reuse(self):
        c = self.c
        req = self.req(0)
        c.admit_request_into_staging(req)
        c.transfer.gather_batch = Mock(side_effect=DrainError("no acknowledgement"))
        inputs = torch.tensor([0]), torch.tensor([5]), torch.tensor([[2, 1]]), 0
        with self.assertRaises(DrainError):
            c.swap_in_selected_pages(*inputs)
        with self.assertRaisesRegex(RuntimeError, "restart this worker"):
            c.release_request(req)
        with self.assertRaisesRegex(RuntimeError, "restart this worker"):
            c.admit_request_into_staging(self.req(0))
        self.assertIn(0, c.requests)

    def test_undrained_import_quarantines_worker(self):
        c = self.c
        a = self.req(0)
        c.admit_request_into_staging(a)
        c.transfer.gather_batch = Mock(
            side_effect=DrainError("no device acknowledgement")
        )
        with self.assertRaises(DrainError):
            c.restore_prefill_prefixes(SimpleNamespace(reqs=[self.req(1)]))
        c.token_to_kv_pool_allocator.free.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "restart this worker"):
            c.release_request(a)
        self.assertIn(0, c.requests)

    def handoff_peers(self):
        source, client = self.c, self.client
        self.setUp()
        dest = self.c
        dest.store = self.sdk.HiSparseStore(client, 128)
        dest.transfer = PageTransfer(dest.store)
        for peer in (source, dest):
            peer.handoff = self.coord.DataSystemPDHandoff(peer, "ab" * 32)
            peer.mem_pool_device.index_key_bytes_per_token = 1
            peer.mem_pool_host = SimpleNamespace(available_size=lambda: 2)
        return source, dest

    def adopt_peers(self, *, length=5, public=True):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        for peer, req in ((p, a), (d, b)):
            peer.handoff = self.coord.DataSystemPDHandoff(peer, "ab" * 32, mode="adopt")
            req.skip_radix_cache_insert = not public
            req.origin_input_ids = array("q", range(length))
            req.kv.kv_allocated_len = length
        self.assertEqual(
            d.prepare_pd_receive(b, length, allow_prefix=True), p.page_size
        )
        self.assertIsNone(p.publish_pd_snapshot(a))
        ticket, nonce, _ = d.handoff.receivers[d.handoff.key(b)]
        claim = d.store.claim_handoff(ticket, nonce)
        return p, d, a, b, claim

    def test_pd_producer_retains_verified_public_pages_as_one_group(self):
        for enabled, calls in (("1", 1), ("0", 7)):
            with (
                self.subTest(enabled=enabled),
                patch.dict(os.environ, HISPARSE_PD_PUBLIC_BATCH=enabled),
            ):
                self.setUp()
                client = self.client
                with patch.object(
                    client, "increase_refs", wraps=client.increase_refs
                ) as retain:
                    p, d, a, b, _ = self.adopt_peers(length=14)
                self.assertEqual(retain.call_count, calls)
                self.assertEqual(sum(client.refcounts.values()), 14)
                self.assertEqual(d.accept_pd_snapshot(b), (True, None))
                with patch.object(
                    client, "decrease_refs", wraps=client.decrease_refs
                ) as release:
                    self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
                self.assertEqual(release.call_count, calls)
                self.assertEqual(sum(client.refcounts.values()), 14)
                d.release_request(b)
                self.assertFalse(any(client.refcounts.values()))

    @patch.dict(os.environ, HISPARSE_PD_PUBLIC_BATCH="1")
    def test_pd_grouped_public_release_retries_only_outstanding_keys(self):
        p, d, a, b, _ = self.adopt_peers()
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        client = p.store._writer
        release = client.decrease_refs

        def partial(keys):
            release(keys[:-1])
            return keys[-1:]

        with patch.object(client, "decrease_refs", side_effect=partial):
            self.assertEqual(p.poll_pd_snapshot(a, False), "pending")
        next(iter(p.handoff.senders.values())).last_check = 0
        with patch.object(client, "decrease_refs", wraps=release) as retry:
            self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
            self.assertEqual(len(retry.call_args.args[0]), 1)
        d.release_request(b)
        self.assertFalse(any(client.refcounts.values()))

    @patch.dict(os.environ, HISPARSE_PD_PUBLIC_BATCH="1")
    def test_pd_producer_rejects_changed_manifest_before_publication(self):
        p, _ = self.handoff_peers()
        p.handoff = self.coord.DataSystemPDHandoff(p, "ab" * 32, mode="adopt")
        a = self.req(0)
        publish = p._publish_page

        def swapped(*args):
            page = publish(*args)
            return {"kv0": page["index0"], "index0": page["kv0"]}

        with patch.object(p, "_publish_page", side_effect=swapped):
            self.assertIn("prefix changed", p.publish_pd_snapshot(a))
        self.assertFalse(p.handoff.senders)
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_same_size_private_role_substitution_cannot_activate(self):
        p, d, a, b, claim = self.adopt_peers()
        claim.shards = dict(claim.shards)
        claim.shards["2/index1"] = claim.shards.pop("2/index0")
        done, error = d.accept_pd_snapshot(b)
        self.assertTrue(done)
        self.assertIn("2/index0", error)
        self.assertNotIn(1, d.requests)
        self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_index_batch_limits_and_late_failure(self):
        for size in ("0", "1025", "invalid"):
            with (
                self.subTest(size=size),
                patch.dict(os.environ, HISPARSE_PD_INDEX_BATCH=size),
                self.assertRaises(ValueError),
            ):
                self.coord.DataSystemPDHandoff(self.c, "ab" * 32)
        with patch.dict(os.environ, HISPARSE_PD_INDEX_BATCH="2"):
            p, d, a, b, _ = self.adopt_peers(length=9)
        with patch.object(
            d.transfer,
            "gather_batch",
            side_effect=[None, RuntimeError("late index failure")],
        ):
            done, error = d.accept_pd_snapshot(b)
        self.assertTrue(done)
        self.assertIn("late index failure", error)
        self.assertEqual(d.handoff.stats["index_batches"], 1)
        self.assertNotIn(1, d.requests)
        self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def _pd_direct_peers(self, mode, *, entries=32, length=5):
        from hisparse_onload import ReadPolicy
        from onload_tests.r9_client_loopback import setup

        channel, reader = setup(mode, source="prepared", batch=2, entries=entries)
        p, d = self.handoff_peers()
        d.store = reader
        p.store = self.sdk.HiSparseStore(
            channel.kv, 4096, namespace="ds-client-loopback", integrity_mode="standard"
        )
        a, b = self.req(0), self.req(1)
        for peer in (p, d):
            peer.transfer = PageTransfer(peer.store, read_policy=ReadPolicy("exact"))
            peer.handoff = self.coord.DataSystemPDHandoff(peer, "ab" * 32, mode="adopt")
            peer.kv_layers[1] = peer.kv_layers[0] + 51
            peer.index_layers[1] = peer.index_layers[0] + 33
            peer.shards.update(("kv1", "index1"))
        for req in (a, b):
            req.origin_input_ids = array("q", range(length))
            req.kv.kv_allocated_len = length
        self.assertEqual(d.prepare_pd_receive(b, length, allow_prefix=True), 2)
        self.assertIsNone(p.publish_pd_snapshot(a))
        for tensor in d.index_layers.values():
            tensor.fill_(216)
        return p, d, a, b, channel

    @patch.dict(os.environ, HISPARSE_PD_PUBLIC_PAGES="1")
    def test_pd_extent_private_rows_and_tail(self):
        from onload_tests.r9_pull_loopback import direct_mock

        for mode in ("staged", "required"):
            for width in (1, 2, 3, 8):
                with (
                    self.subTest(mode=mode, width=width),
                    patch.dict(os.environ, HISPARSE_PD_EXTENT_PAGES=str(width)),
                    direct_mock(),
                ):
                    self._check_pd_extents(mode, width)

    def _check_pd_extents(self, mode, width):
        self.setUp()
        p, d, a, b, link = self._pd_direct_peers(mode, length=13)
        count = (5 + width - 1) // width
        self.assertEqual(p.handoff.stats["private_kv_objects_written"], 2 * (count + 1))
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        history = d.requests[1]
        self.assertEqual(d.handoff.stats["public_pages"], 1)
        self.assertEqual(d.handoff.stats["private_kv_objects"], 2 * (count + 1))
        self.assertEqual(d.handoff.stats["private_kv_copy_bytes"], 0)
        self.assertEqual(len(link.kv.imported), 2 * (count + 2))
        self.assertEqual(len(history.pages), 14)
        if width > 1:
            self.assertIs(history.pages[0, 1][1], history.pages[0, 2][1])
            self.assertNotEqual(history.pages[0, 1][1], history.pages[1, 1][1])
            self.assertEqual(history.pages[0, 1][1].size, 6 * min(5, width))
        self.assertEqual(history.pd_tail[0][1].size, 6)
        d._write_rows(history, 13, [0], d.kv_layers, decode=True)
        controls = (list(link.kv.events), list(link.kv.gets), list(link.kv.lookups))
        before = d.transfer.stats()
        wanted = [1, 2, 5, 8, 11, 12, 13]
        plan = [(1, src, dst) for dst, src in enumerate(wanted)]
        for layer in d.kv_layers:
            d.kv_layers[layer].fill_(211)
            d._apply_plan(plan, layer)
            expected = p.kv_layers[layer][wanted[:-1] + [0]]
            torch.testing.assert_close(d.kv_layers[layer][: len(wanted)], expected)
            self.assertTrue((d.kv_layers[layer][len(wanted) :] == 211).all())
        with self.assertRaisesRegex(ValueError, "outside committed"):
            d._apply_plan([(1, 14, 9)], 0)
        self.assertEqual(controls, (link.kv.events, link.kv.gets, link.kv.lookups))
        after = d.transfer.stats()
        for key in ("pull_selected_bytes", "pull_unique_bytes"):
            self.assertEqual(after[key] - before[key], len(wanted) * 3 * 2)
        d.release_request(b)
        self.assertFalse(link.kv.imported or link.kv.regions or history.pd_extents)
        self.assertFalse(any(link.kv.refcounts.values()))
        d.transfer.close_reads()

    @patch.dict(os.environ, HISPARSE_PD_EXTENT_PAGES="2", HISPARSE_PD_PUBLIC_PAGES="0")
    def test_pd_extent_role_or_schema_substitution_rejected(self):
        for field in ("metadata", "role", "index", "missing"):
            with self.subTest(field=field):
                self.setUp()
                p, d, a, b, claim = self.adopt_peers(length=9)
                self.assertEqual(claim.metadata["schema"], "sglang-dsa-extents-v3")
                self.assertEqual(claim.metadata["public"], [])
                self.assertNotIn("1/kv0", claim.shards)
                if field == "metadata":
                    claim.metadata["extent_pages"] = 3
                else:
                    claim.shards = dict(claim.shards)
                    role = "index0" if field == "index" else "kv0"
                    other = claim.shards.pop(f"2/{role}")
                    if field != "missing":
                        claim.shards[f"2/{role}"] = claim.shards[f"0/{role}"]
                        claim.shards[f"0/{role}"] = other
                done, error = d.accept_pd_snapshot(b)
                self.assertTrue(done and error)
                self.assertNotIn(1, d.requests)
                self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
                self.assertFalse(any(p.store._writer.refcounts.values()))

    @patch.dict(os.environ, HISPARSE_PD_EXTENT_PAGES="3", HISPARSE_PD_PUBLIC_PAGES="2")
    def test_pd_extent_boundaries_after_prefix_rejection(self):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        for peer, req in ((p, a), (d, b)):
            peer.handoff = self.coord.DataSystemPDHandoff(peer, "ab" * 32, mode="adopt")
            req.origin_input_ids = array("q", range(12))
            req.kv.kv_allocated_len = 12
        publish = p._publish_page
        rejected = p.handoff._prefix_keys(a, 12)[1]

        def prefix(key, *args):
            return None if key == rejected else publish(key, *args)

        with patch.object(p, "_publish_page", side_effect=prefix):
            self.assertIsNone(p.publish_pd_snapshot(a))
        d.prepare_pd_receive(b, 12, allow_prefix=True)
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        state = d.requests[1]
        self.assertEqual(d.handoff.stats["public_pages"], 1)
        self.assertEqual(
            [state.pages[0, i][1].size for i in range(6)], [6, 18, 18, 18, 12, 12]
        )
        self.assertFalse(state.pd_tail)
        d.kv_layers[0].zero_()
        d._apply_plan([(1, pos, pos) for pos in range(12)], 0)
        torch.testing.assert_close(d.kv_layers[0][:12], p.kv_layers[0][:12])
        del state.pages[0, 2]
        with self.assertRaises(KeyError):
            d._apply_plan([(1, 4, 0)], 0)
        del state.pages[0, 1]
        d._apply_plan([(1, 6, 0)], 0)
        torch.testing.assert_close(d.kv_layers[0][0], p.kv_layers[0][6])
        d.release_request(b)
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_extent_limits_and_write_window_failure(self):
        p, _ = self.handoff_peers()
        for variable, value in (
            ("HISPARSE_PD_EXTENT_PAGES", "0"),
            ("HISPARSE_PD_EXTENT_PAGES", "257"),
            ("HISPARSE_PD_PUBLIC_PAGES", "-1"),
        ):
            with (
                self.subTest(variable=variable, value=value),
                patch.dict(os.environ, {variable: value}),
            ):
                with self.assertRaises(ValueError):
                    self.coord.DataSystemPDHandoff(p, "ab" * 32, mode="adopt")
                legacy = self.coord.DataSystemPDHandoff(p, "ab" * 32, mode="copy")
                self.assertFalse(legacy.extent_protocol)
        a = self.req(0)
        a.origin_input_ids = array("q", range(12))
        a.kv.kv_allocated_len = 12
        p.store = self.sdk.HiSparseStore(p.store._writer, 12)
        p.transfer = PageTransfer(p.store)
        with patch.dict(
            os.environ, HISPARSE_PD_EXTENT_PAGES="3", HISPARSE_PD_PUBLIC_PAGES="1"
        ):
            p.handoff = self.coord.DataSystemPDHandoff(p, "ab" * 32, mode="adopt")
        self.assertIn("failed", p.publish_pd_snapshot(a))
        self.assertFalse(p.handoff.senders)
        self.assertFalse(any(p.store._writer.refcounts.values()))

    @patch.dict(
        os.environ,
        HISPARSE_PD_PIPELINE="1",
        HISPARSE_PD_LAYER_KEYS="2",
        HISPARSE_PD_GRANT_KEYS="2",
        HISPARSE_PD_INDEX_BATCH="4",
        HISPARSE_PD_JOIN_READS="1",
    )
    def test_pd_pipeline_prepares_layers_during_indexer_and_drains_grants(self):
        from onload_tests.r9_pull_loopback import direct_mock

        for mode in ("staged", "required"):
            with self.subTest(mode=mode), direct_mock():
                self._check_pd_overlap(mode)

    def _check_pd_overlap(self, mode):
        self.setUp()
        p, d, a, b, channel = self._pd_direct_peers(mode)
        self.assertTrue(d.transfer.pd_pipeline)
        kv = channel.kv
        starts, foreground = Event(), Event()
        grants = []
        prepare = kv.prepare_direct_reads
        gather = channel.tx.gather_scoped

        def retain(keys, *args, **kwargs):
            if len(kv.objects[keys[0]]) == 6:
                grants.extend(kv.objects[k] for k in keys)
                if len(grants) == 4:
                    starts.set()
                    self.assertTrue(foreground.wait(5))
            return prepare(keys, *args, **kwargs)

        def load_index(*args, **kwargs):
            self.assertNotIn(1, d.requests)
            self.assertTrue(starts.wait(5))
            foreground.set()
            return gather(*args, **kwargs)

        with (
            patch.object(kv, "prepare_direct_reads", side_effect=retain),
            patch.object(channel.tx, "gather_scoped", side_effect=load_index),
        ):
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        self.assertEqual(len(grants), 6)
        self.assertEqual([x[0] for x in grants], [0, 6, 12, 51, 57, 63])
        self.assertEqual(d.handoff.stats["pipeline_admissions"], 1)
        self.assertEqual(d.handoff.stats["index_batches"], 2)
        self.assertEqual(d.handoff.stats["index_entries"], 6)
        self.assertEqual(d.transfer.stats()["pull_calls"], 4)
        for i in (0, 1):
            torch.testing.assert_close(d.index_layers[i][:2], p.index_layers[i][:2])
            self.assertEqual(
                d.index_layers[i][2].tolist(), [8 + i * 33, 216, 10 + i * 33, 216]
            )
            d._apply_plan([(1, 1, 8), (1, 4, 9)], i)
            torch.testing.assert_close(d.kv_layers[i][8:10], p.kv_layers[i][[1, 4]])
        d.release_request(b)
        self.assertFalse(kv.imported or kv.regions or any(kv.refcounts.values()))
        d.transfer.close_reads()

    @patch.dict(
        os.environ,
        HISPARSE_PD_PIPELINE="1",
        HISPARSE_PD_LAYER_KEYS="2",
        HISPARSE_PD_GRANT_KEYS="2",
        HISPARSE_PD_INDEX_BATCH="2",
        HISPARSE_PD_JOIN_READS="1",
    )
    def test_pd_pipeline_discards_incomplete_local_table_on_failure(self):
        from onload_tests.r9_pull_loopback import direct_mock

        for reason in ("budget", "index"):
            with self.subTest(reason=reason), direct_mock(), ExitStack() as stack:
                self.setUp()
                p, d, a, b, channel = self._pd_direct_peers(
                    "staged", entries=6 if reason == "budget" else 32
                )
                if reason == "index":
                    stack.enter_context(
                        patch.object(
                            channel.tx,
                            "gather_scoped",
                            side_effect=ValueError("index failed"),
                        )
                    )
                done, error = d.accept_pd_snapshot(b)
                self.assertTrue(done)
                self.assertTrue(error)
                self.assertNotIn(1, d.requests)
                self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
                kv = channel.kv
                self.assertFalse(
                    kv.imported or kv.regions or any(kv.refcounts.values())
                )
                d.transfer.close_reads()

    @patch.dict(os.environ, HISPARSE_PD_PIPELINE="0", HISPARSE_PD_INDEX_BATCH="2")
    def test_pd_serial_import_reuses_index_capacity_for_kv(self):
        from onload_tests.r9_pull_loopback import direct_mock

        with direct_mock():
            p, d, a, b, channel = self._pd_direct_peers("staged", entries=6)
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
            self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
            self.assertEqual(len(channel.kv.imported), 6)
            self.assertEqual(d.handoff.stats["pipeline_admissions"], 0)
            d.release_request(b)
            self.assertFalse(channel.kv.regions or channel.kv.imported)
            d.transfer.close_reads()

    @patch.dict(os.environ, HISPARSE_WRITE_PIPELINE="2")
    def test_pd_private_index_writes_are_drained_before_publication(self):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        for peer, req in ((p, a), (d, b)):
            peer.transfer = PageTransfer(peer.store, profile=True)
            peer.handoff = self.coord.DataSystemPDHandoff(peer, "ab" * 32, mode="adopt")
            req.skip_radix_cache_insert = True
        self.addCleanup(p._write_pipeline.close)
        self.assertEqual(d.prepare_pd_receive(b, 5, allow_prefix=True), 2)
        self.assertIsNone(p.publish_pd_snapshot(a))
        self.assertEqual(p.transfer.stats()["write_pipeline_pages"], 6)
        self.assertEqual(p.store.window_used, 0)
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        torch.testing.assert_close(d.index_layers[0][:2], p.index_layers[0][:2])
        d.release_request(b)
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_reference_table_and_first_append_avoid_kv_copy(self):
        p, d, a, b, claim = self.adopt_peers()
        self.assertEqual(claim.metadata["schema"], "sglang-dsa-adopt-v2")
        self.assertEqual(len(claim.metadata["public"]), 2)
        self.assertEqual(claim.metadata["tail_rows"], 1)
        old = claim.shards["2/kv0"]
        d.kv_layers[0].fill_(234)
        d.index_layers[0].fill_(155)
        d.req_to_token_pool.req_to_token = torch.arange(16).expand(2, -1).clone()
        d.req_to_token_pool.req_to_token[1, :5] = torch.arange(6, 11)
        client = p.store._writer
        with (
            patch.object(
                client, "get_read_only_buffers", wraps=client.get_read_only_buffers
            ) as get,
            patch.object(
                d.transfer, "retain_scoped_reads", wraps=d.transfer.retain_scoped_reads
            ) as bind,
        ):
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
            self.assertEqual(bind.call_count, 2)
            state = d.requests[1]
            self.assertEqual(state.pages[0, 2][1], old)
            self.assertIs(state.pages[0, 2][0].store, claim.store)
            self.assertEqual(p.store.handoff_status(claim.ticket), "adopted")
            self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
            self.assertTrue(client.exist([old.key])[0])
            self.assertEqual(d.index_layers[0][5].tolist(), [8, 155, 10, 155])
            self.assertTrue(torch.equal(d.index_layers[0][3:5], p.index_layers[0][:2]))
            d._write_rows(state, 5, [0], d.kv_layers, decode=True)
            self.assertNotEqual(state.pages[0, 2][1], old)
            self.assertEqual(state.pd_tail[0][1], old)
            self.assertNotIn(
                old.key, [k for args, _ in get.call_args_list for k in args[0]]
            )
        with (
            patch.object(d.store, "claim_handoff", side_effect=AssertionError),
            patch.object(d.store, "resolve_snapshot", side_effect=AssertionError),
        ):
            for _ in range(128):
                d._apply_plan([(1, 3, 7), (1, 4, 8), (1, 5, 9)], 0)
        self.assertTrue(torch.equal(d.kv_layers[0][7:9], p.kv_layers[0][3:5]))
        self.assertTrue(torch.equal(d.kv_layers[0][9], d.kv_layers[0][0]))
        self.assertEqual(d.handoff.stats["private_kv_copy_bytes"], 0)
        self.assertEqual(d.handoff.stats["private_kv_referenced_bytes"], 6)
        d.release_request(b)
        self.assertFalse(client.exist([old.key])[0])
        self.assertEqual(p.store.handoff_status(claim.ticket), "released")
        self.assertFalse(any(client.refcounts.values()))

    def test_pd_adopt_private_full_pages_and_lost_response(self):
        p, d, a, b, claim = self.adopt_peers(length=9, public=False)
        self.assertFalse(claim.metadata["public"])
        adopt = claim.adopt

        def lost():
            adopt()
            raise OSError("response lost")

        with patch.object(claim, "adopt", side_effect=lost):
            self.assertEqual(d.accept_pd_snapshot(b), (False, None))
        self.assertNotIn(1, d.requests)
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        d.handoff.receipts[d.handoff.key(b)].retry_at = 0
        with patch.object(
            d.transfer, "retain_scoped_reads", side_effect=AssertionError
        ):
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(len(d.requests[1].pages), 5)
        d._apply_plan([(1, 0, 9), (1, 7, 10), (1, 8, 11)], 0)
        torch.testing.assert_close(d.kv_layers[0][9:12], p.kv_layers[0][[0, 7, 8]])
        d.release_request(b)
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_public_only_and_release_before_prefill_poll(self):
        p, d, a, b, claim = self.adopt_peers(length=4)
        self.assertEqual(len(claim.shards), 0)
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertFalse(d.requests[1].pd_tail)
        d._apply_plan([(1, 0, 10), (1, 3, 11)], 0)
        torch.testing.assert_close(d.kv_layers[0][10:12], p.kv_layers[0][[0, 3]])
        d.release_request(b)
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_bad_manifest_or_preparation_rolls_back_before_install(self):
        for fault in ("digest", "index", "bind", "overlap"):
            with self.subTest(fault=fault):
                self.setUp()
                p, d, a, b, claim = self.adopt_peers()
                with ExitStack() as stack:
                    if fault == "overlap":
                        d.req_to_token_pool.req_to_token = torch.zeros_like(
                            d.req_to_token_pool.req_to_token
                        )
                    if fault == "digest":
                        claim.metadata["public_digest"] = "not-the-offered-generation"
                    if fault == "index":
                        stack.enter_context(
                            patch.object(
                                d.transfer,
                                "gather_batch",
                                side_effect=RuntimeError("bad index"),
                            )
                        )
                    if fault == "bind":
                        stack.enter_context(
                            patch.object(
                                d.transfer,
                                "retain_scoped_reads",
                                side_effect=[lambda: None, BufferError("no grants")],
                            )
                        )
                    done, error = d.accept_pd_snapshot(b)
                    self.assertTrue(done)
                    self.assertIsNotNone(error)
                self.assertNotIn(1, d.requests)
                self.assertEqual(p.store.handoff_status(claim.ticket), "aborted")
                self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
                self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_drain_grants_before_source_retirement(self):
        p, d, a, b, _ = self.adopt_peers(public=False)
        releases = []

        def retain(items):
            guards = [scope.acquire_cached_read_guard(ref) for scope, ref in items]

            def release():
                releases.append(len(guards))
                for guard in guards:
                    guard.release()

            return release

        with patch.object(d.transfer, "retain_scoped_reads", side_effect=retain):
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(releases, [3])
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        holder = d.requests[1].pd_history.adopted
        with self.assertRaises(BufferError):
            holder.release()
        d.release_request(b)
        self.assertEqual(releases, [3, 3])
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_cancel_after_confirmation_reclaims_transferred_source(self):
        p, d, a, b, claim = self.adopt_peers()
        adopt = claim.adopt

        def lost():
            adopt()
            raise OSError("lost")

        with patch.object(claim, "adopt", side_effect=lost):
            self.assertEqual(d.accept_pd_snapshot(b), (False, None))
        d.cancel_pd_receive(b)
        d.handoff.detached[d.handoff.key(b)].retry_at = 0
        d.handoff.reap()
        self.assertFalse(d.requests)
        self.assertFalse(d.handoff.detached)
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        self.assertFalse(any(p.store._writer.refcounts.values()))

    @patch.dict(
        os.environ,
        HISPARSE_PRIVATE_TAIL_BYTES="4096",
        HISPARSE_ASYNC_SEAL_DEPTH="4",
        HISPARSE_ASYNC_SEAL_WORKERS="2",
    )
    def test_pd_adopt_214_then_128_appends_with_remapped_index_and_split_tail(self):
        p, d = self.handoff_peers()
        a, b = self.req(0), self.req(1)
        client = p.store._writer
        for c, req in ((p, a), (d, b)):
            c.store = self.sdk.HiSparseStore(client, 65536)
            c.transfer = PageTransfer(c.store, profile=True)
            c.handoff = self.coord.DataSystemPDHandoff(c, "ab" * 32, mode="adopt")
            c.page_size = 64
            c.row_layout = RowLayout.linear(64, 3)
            c.mem_pool_host.available_size = lambda: 64
            c.req_to_token_pool.req_to_token = torch.arange(512).repeat(2, 1)
            c.kv_layers = {
                i: ((torch.arange(1536) + i) % 251).to(torch.uint8).reshape(512, 3)
                for i in range(2)
            }
            c.index_layers = {0: torch.arange(1024).to(torch.uint8).reshape(8, 128)}
            c.shards = {"kv0", "kv1", "index0"}
            req.kv.kv_allocated_len = 214
            req.origin_input_ids = array("q", range(214))
        d.req_to_token_pool.req_to_token[1, :256] = torch.cat(
            [torch.arange(q * 64, (q + 1) * 64) for q in [3, 0, 4, 2]]
        )
        d.index_layers[0].fill_(222)
        self.assertEqual(d.prepare_pd_receive(b, 214, allow_prefix=True), 64)
        allowed = p._prefix_keys(a, 128)
        with patch.object(p, "_prefix_keys", return_value=allowed):
            self.assertIsNone(p.publish_pd_snapshot(a))
        self.assertEqual(d.accept_pd_snapshot(b), (True, None))
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        state = d.requests[1]
        self.addCleanup(d._write_pipeline.close)
        self.assertEqual(len(state.pages), 8)
        self.assertEqual(d.handoff.stats["public_pages"], 2)
        self.assertEqual(d.handoff.stats["private_pages"], 2)
        for src, dst in enumerate([3, 0, 4]):
            torch.testing.assert_close(d.index_layers[0][dst], p.index_layers[0][src])
        for start in (0, 64):
            torch.testing.assert_close(
                d.index_layers[0][2, start : start + 22],
                p.index_layers[0][3, start : start + 22],
            )
            self.assertEqual(d.index_layers[0][2, start + 22].item(), 222)
        # Old and appended values intentionally differ at the logical boundary.
        d.kv_layers[0][214:342].fill_(91)
        d.kv_layers[1][214:342].fill_(93)
        with (
            patch.object(d.store, "resolve_snapshot", side_effect=AssertionError),
            patch.object(d.store, "claim_handoff", side_effect=AssertionError),
        ):
            for pos in range(214, 342):
                d._write_rows(state, pos, [pos], d.kv_layers, decode=True)
                for layer in (0, 1):
                    d._apply_plan(
                        [
                            (1, row, 400 + i)
                            for i, row in enumerate((5, 80, 174, 213, 214, pos))
                        ],
                        layer,
                    )
                    torch.testing.assert_close(
                        d.kv_layers[layer][400:404],
                        p.kv_layers[layer][[5, 80, 174, 213]],
                    )
                    self.assertEqual(
                        d.kv_layers[layer][404:406].tolist(), [[91 + 2 * layer] * 3] * 2
                    )
        self.assertEqual(state.length, 342)
        d.release_request(b)
        self.assertEqual(d.transfer.stats().get("write_base_read_bytes", 0), 0)
        self.assertGreaterEqual(d.transfer.stats()["seal_confirmed"], 2)
        self.assertFalse(any(client.refcounts.values()))

    @patch.dict(
        os.environ,
        HISPARSE_PD_PIPELINE="0",
        HISPARSE_PD_INDEX_BATCH="128",
        HISPARSE_PD_GRANT_KEYS="128",
    )
    def test_pd_client_read_prepares_once_and_releases_both_scopes(self):
        from hisparse_onload import ReadPolicy
        from onload_tests.r9_client_loopback import setup
        from onload_tests.r9_pull_loopback import direct_mock

        for mode, route in (
            ("staged", "adopt"),
            ("required", "adopt"),
            ("staged", "copy"),
            ("required", "copy"),
        ):
            with self.subTest(mode=mode, route=route), direct_mock():
                self.setUp()
                channel, reader = setup(mode, source="prepared")
                p, d = self.handoff_peers()
                d.store = reader
                p.store = self.sdk.HiSparseStore(
                    channel.kv,
                    4096,
                    namespace="ds-client-loopback",
                    rh2d_mode=mode,
                    integrity_mode="standard",
                )
                p.store._hisparse_pull = channel.tx
                p.store._hisparse_pull_foreground = True
                a, b = self.req(0), self.req(1)
                for peer in (p, d):
                    peer.transfer = PageTransfer(
                        peer.store, read_policy=ReadPolicy("exact")
                    )
                    peer.handoff = self.coord.DataSystemPDHandoff(
                        peer, "ab" * 32, mode=route
                    )
                self.assertEqual(d.prepare_pd_receive(b, 5, allow_prefix=True), 2)
                self.assertIsNone(p.publish_pd_snapshot(a))
                self.assertFalse(channel.kv.events)
                self.assertEqual(d.accept_pd_snapshot(b), (True, None))
                self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
                kv = (
                    [("grant", 3)] if route == "adopt" else [("grant", 2), ("grant", 1)]
                )
                self.assertEqual(channel.kv.events, [("grant", 3), ("release", 3), *kv])
                self.assertTrue(
                    torch.equal(d.index_layers[0][:2], p.index_layers[0][:2])
                )
                d._write_rows(d.requests[1], 5, [0], d.kv_layers, decode=True)
                before = (
                    list(channel.kv.events),
                    list(channel.kv.gets),
                    list(channel.kv.lookups),
                )
                metrics = d.transfer.stats()
                d.kv_layers[0][6:].zero_()
                for _ in range(128):
                    d._apply_plan([(1, 1, 8), (1, 4, 9), (1, 5, 10)], 0)
                self.assertEqual(
                    before, (channel.kv.events, channel.kv.gets, channel.kv.lookups)
                )
                after = d.transfer.stats()
                for counter in ("pull_selected_bytes", "pull_unique_bytes"):
                    self.assertEqual(after[counter] - metrics[counter], 128 * 9)
                calls = (
                    1
                    if d.transfer.join_client_reads
                    else (3 if route == "adopt" else 2)
                )
                self.assertEqual(
                    after["pull_calls"] - metrics["pull_calls"], 128 * calls
                )
                torch.testing.assert_close(
                    d.kv_layers[0][8:11], p.kv_layers[0][[1, 4, 0]]
                )
                d.release_request(b)
                self.assertFalse(channel.kv.imported)
                self.assertFalse(channel.kv.regions)
                self.assertFalse(any(channel.kv.refcounts.values()))
                d.transfer.close_reads()

    def test_pd_adopt_rejected_or_ambiguous_reference_transfer(self):
        p, d, a, b, claim = self.adopt_peers()
        with patch.object(claim, "adopt", side_effect=KeyError("no immutable source")):
            self.assertEqual(d.accept_pd_snapshot(b), (False, None))
        d.handoff.receipts[d.handoff.key(b)].retry_at = 0
        done, error = d.accept_pd_snapshot(b)
        self.assertTrue(done)
        self.assertIn("rejected", error)
        self.assertFalse(d.requests)
        self.assertEqual(p.poll_pd_snapshot(a, False), "failed")
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_shared_prefix_two_rooms_and_early_retirement(self):
        p, d = self.handoff_peers()
        d.store = self.sdk.HiSparseStore(p.store._writer, 8)
        d.transfer = PageTransfer(d.store)
        d.req_to_token_pool.req_to_token = torch.arange(16).repeat(2, 1)
        d.req_to_token_pool.req_to_token[1, :5] += 6
        for peer in (p, d):
            peer.handoff = self.coord.DataSystemPDHandoff(peer, "ab" * 32, mode="adopt")
        requests = []
        for i in range(2):
            a, b = self.req(0), self.req(i)
            a.bootstrap_room = b.bootstrap_room = 74321 + i
            p.kv_layers[0][4].fill_(i + 1)
            d.prepare_pd_receive(b, 5, allow_prefix=True)
            self.assertIsNone(p.publish_pd_snapshot(a))
            self.assertEqual(d.accept_pd_snapshot(b), (True, None))
            self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
            requests.append(b)
        self.assertEqual(d.handoff.stats["index_batches"], 4)
        first, second = d.requests[0], d.requests[1]
        self.assertEqual(first.pages[0, 0][1], second.pages[0, 0][1])
        self.assertNotEqual(first.pages[0, 2][1], second.pages[0, 2][1])
        d._apply_plan([(0, 4, 10), (1, 4, 11)], 0)
        self.assertEqual(d.kv_layers[0][10:12].tolist(), [[1] * 3, [2] * 3])
        d.release_request(requests[0])
        d._apply_plan([(1, 0, 10), (1, 4, 11)], 0)
        torch.testing.assert_close(d.kv_layers[0][10:12], p.kv_layers[0][[0, 4]])
        d.release_request(requests[1])
        self.assertFalse(any(p.store._writer.refcounts.values()))

    def test_pd_adopt_uncertain_receipt_never_installs_to_reused_slot(self):
        p, d, a, b, claim = self.adopt_peers()
        writer = d.store._writer
        commit = writer.set_immutable

        def lost(key, record, **options):
            commit(key, record, **options)
            if (
                ".handoff-end." in key
                and json.loads(bytes(record)).get("state") == "adopted"
            ):
                raise OSError("lost reply from DS")

        with patch.object(writer, "set_immutable", side_effect=lost):
            self.assertEqual(d.accept_pd_snapshot(b), (False, None))
        self.assertTrue(claim.adoption_pending)
        self.assertEqual(p.poll_pd_snapshot(a, False), "acked")
        key = d.handoff.key(b)
        b.kv.req_pool_idx = 0
        d.handoff.receipts[key].retry_at = 0
        done, error = d.accept_pd_snapshot(b)
        self.assertTrue(done)
        self.assertIn("slot changed", error)
        self.assertFalse(d.requests)
        d.handoff.reap()
        self.assertFalse(d.handoff.detached)
        self.assertEqual(p.store.handoff_status(claim.ticket), "released")
        self.assertFalse(any(p.store._writer.refcounts.values()))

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
