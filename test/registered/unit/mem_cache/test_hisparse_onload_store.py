# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project
"""Developer tests for the DataSystem storage core and the miss-plan split. No torch or GPU is needed:

    python3 sglang/test/registered/unit/mem_cache/test_hisparse_onload_store.py
"""
from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

SGLANG_ROOT = Path(__file__).resolve().parents[4]
PACKAGE = SGLANG_ROOT / "python" / "sglang" / "srt" / "mem_cache" / "hisparse_onload"
sys.path.insert(0, str(SGLANG_ROOT.parent / "yuanrong-datasystem" / "python"))


def _load(name: str):
    try:
        import yr.datasystem  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "yr.datasystem._build_features":
            raise
        features = types.ModuleType("yr.datasystem._build_features")
        features.STREAM_EXPORTS = []
        sys.modules["yr.datasystem._build_features"] = features
    spec = importlib.util.spec_from_file_location(f"hisparse_onload.{name}", PACKAGE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


page_store = _load("page_store")
swap_plan = _load("swap_plan")

from yr.datasystem.hisparse_onload.contract import Locality, ObjectRef, Status  # noqa: E402
from yr.datasystem.hisparse_onload.datasystem_source import DataSystemSource  # noqa: E402
from yr.datasystem.hisparse_onload.native_backend import NativeBackend  # noqa: E402

PAGE = np.arange(16, dtype=np.uint8)


class _Buffer:
    def __init__(self, data):
        self.data = data

    def immutable_data(self):
        return memoryview(self.data)


class FakeWorker:
    """The calls the DataSystem source makes to a worker, with the pages held in memory."""

    def __init__(self, pages=None):
        self.pages = dict(pages or {})
        self.reads = 0
        self.down = False

    def exist(self, keys):
        if self.down:
            raise RuntimeError("worker unavailable")
        return [key in self.pages for key in keys]

    def get_read_only_buffers(self, keys, timeout_ms=0):
        self.reads += 1
        return [None if key not in self.pages else _Buffer(self.pages[key]) for key in keys]

    def mset(self, keys, vals, write_mode=None, ttl_second=0, existence_opt=None):
        if self.down:
            raise RuntimeError("worker unavailable")
        for key, val in zip(keys, vals):
            self.pages.setdefault(key, bytes(val))
        return []


class PageStoreTests(unittest.TestCase):
    def setUp(self):
        self.backend = NativeBackend(budget_bytes=1 << 16)
        self.store = page_store.PageStore(self.backend, compatibility_id="model-a")

    def tearDown(self):
        self.backend.close()

    def test_prefix_stops_at_the_first_unpublished_page_and_published_pages_are_never_rewritten(self):
        self.assertTrue(self.store.write("k0", PAGE))
        self.assertTrue(self.store.write("k1", PAGE + 1))
        self.assertEqual(self.store.prefix_length(["k0", "k1", "k2", "k3"]), 2)
        self.assertTrue(self.store.write("k1", PAGE + 7))
        destination = np.full(16, 0xEE, dtype=np.uint8)
        self.assertTrue(self.store.read("k1", destination))
        np.testing.assert_array_equal(destination, PAGE + 1)

    def test_remote_page_is_fetched_once_before_it_is_read(self):
        self.store.write("k0", PAGE)
        self.backend.evict("k0")
        self.assertEqual(self.backend.locality("k0"), Locality.REMOTE)
        destination = np.full(16, 0xEE, dtype=np.uint8)
        self.assertTrue(self.store.read("k0", destination))
        np.testing.assert_array_equal(destination, PAGE)
        self.assertEqual(self.backend.locality("k0"), Locality.LOCAL)

    def test_absent_and_pending_pages_leave_the_destination_untouched(self):
        destination = np.full(16, 0xEE, dtype=np.uint8)
        self.assertFalse(self.store.read("absent", destination))
        self.store.write("k1", PAGE + 2)
        self.backend.evict("k1")
        self.backend.defer_transfers(True)
        self.assertFalse(self.store.read("k1", destination))
        self.assertEqual(destination.min(), 0xEE)
        self.store.fetch = lambda refs: [self.backend.finish_transfer(ref.key, ref.content_version) for ref in refs]
        self.assertTrue(self.store.read("k1", destination))
        np.testing.assert_array_equal(destination, PAGE + 2)


class PageStoreSourceTests(unittest.TestCase):
    """Finished pages live in a worker; the store keeps the working set and asks the worker for the rest."""

    def setUp(self):
        self.backend = NativeBackend(budget_bytes=1 << 16, external_backing=True)
        self.worker = FakeWorker({"k9": (PAGE + 9).tobytes()})
        self.store = page_store.PageStore(self.backend, source=DataSystemSource(self.backend, self.worker))

    def tearDown(self):
        self.backend.close()

    def test_page_held_only_by_the_worker_is_published_and_read(self):
        self.assertTrue(self.store.exists("k9"))
        self.assertEqual(self.store.prefix_length(["k9", "absent"]), 1)
        destination = np.full(16, 0xEE, dtype=np.uint8)
        self.assertTrue(self.store.read("k9", destination))
        np.testing.assert_array_equal(destination, PAGE + 9)
        self.assertEqual((self.store.version("k9"), self.worker.reads), (1, 1))
        untouched = np.full(16, 0xEE, dtype=np.uint8)
        self.assertFalse(self.store.read("absent", untouched))
        self.assertEqual(untouched.min(), 0xEE)

    def test_written_page_reaches_the_worker_first_and_is_read_back_after_eviction(self):
        self.assertTrue(self.store.write("k5", PAGE + 5))
        self.assertEqual(self.worker.pages["k5"], (PAGE + 5).tobytes())
        self.assertEqual(self.backend.evict("k5"), Status.OK)
        destination = np.full(16, 0xEE, dtype=np.uint8)
        self.assertTrue(self.store.read("k5", destination))
        np.testing.assert_array_equal(destination, PAGE + 5)
        self.assertEqual(self.worker.reads, 1)
        self.worker.down = True
        self.assertFalse(self.store.write("k6", PAGE + 6))
        self.assertFalse(self.store.exists("k6"))
        self.assertEqual(self.backend.resolve(["k6"])[0].manifest_version, -1)


class SplitMissPlanTests(unittest.TestCase):
    def test_rows_are_split_by_page_and_keep_their_order(self):
        source = np.array([[0, 65, 130, 3], [200, 1, 64, 5]], dtype=np.int64)
        target = np.array([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=np.int32)
        counts = np.array([4, 3])
        ready_src, ready_dst, ready_count, pending_src, pending_dst, pending_count = swap_plan.split_miss_plan(
            source, target, counts, readable={0, 2}, page_size=64)
        self.assertEqual(ready_src[0, :3].tolist(), [0, 130, 3])
        self.assertEqual(ready_dst[1, 0], 21)
        self.assertEqual(ready_count.tolist(), [3, 1])
        self.assertEqual(pending_src[0, 0], 65)
        self.assertEqual(pending_dst[1, :2].tolist(), [20, 22])
        self.assertEqual(pending_count.tolist(), [1, 2])

    def test_callable_readability_replaces_page_lookup(self):
        source = np.array([[4, 7, 9]], dtype=np.int64)
        target = np.array([[0, 1, 2]], dtype=np.int32)
        ready_src, _, ready_count, pending_src, _, pending_count = swap_plan.split_miss_plan(
            source, target, np.array([2]), readable=lambda rows: rows % 2 == 0)
        self.assertEqual(ready_src[0, 0], 4)
        self.assertEqual(ready_count.tolist(), [1])
        self.assertEqual(pending_src[0, 0], 7)
        self.assertEqual(pending_count.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
