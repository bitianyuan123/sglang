# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project
"""HiCache pages as DataSystem objects. No torch: callers pass page bytes and get them back in place.

One storage key is one object. A page is published as soon as its single shard has committed, so a key
that exists is always readable. Keys are content addresses: a published page is never rewritten, and a
second writer that loses the race sees a conflict and reports success.

Performance rules:
- one resolve per lookup batch; a prefix query never issues more than that, plus one question to the source
  for the pages that are not published here;
- a page that is not local is fetched once under the step's byte budget and then copied under a lease; a page
  the store has never held is registered by the fetch hook before that one prefetch;
- digests are computed by the native store at commit; no hashing runs in Python;
- backend calls are serialized by one lock because HiCache issues them from its backup and prefetch
  threads; the lock is never held while a caller's transfer hook is running its own completion.
"""
from __future__ import annotations

import itertools
import threading
from typing import Callable, Optional, Sequence

import numpy as np

from yr.datasystem.hisparse_onload.contract import (
    Access, AckLevel, GatherPlan, Locality, Manifest, ObjectRef, RowLayout, ShardRef, Status, Terminal,
    WriteIntent, WriteRange,
)

# Page keys are content addresses, so a page registered from its source needs no other version than this one.
REGISTERED_VERSION = 1


class PageStore:
    def __init__(self, backend, compatibility_id: str = "sglang", byte_budget: int = 64 << 20,
                 fetch: Optional[Callable[[Sequence[ObjectRef]], None]] = None, source=None):
        self.backend = backend
        self.compatibility_id = compatibility_id
        self.byte_budget = byte_budget
        self.fetch = fetch if fetch is not None else source
        # A source is a fetch hook that also holds the pages finished by any host.
        self.source = source
        self._lock = threading.Lock()
        self._epochs = itertools.count(1)

    def prefix_length(self, keys: Sequence[str]) -> int:
        """Number of leading keys whose page is published, here or at the source."""
        if not keys:
            return 0
        with self._lock:
            hints = self.backend.resolve(list(keys))
        count = 0
        for hint in hints:
            if hint.manifest_version < 0:
                break
            count += 1
        if self.source is not None:
            for held in self.source.published(keys[count:]):
                if not held:
                    break
                count += 1
        return count

    def exists(self, key: str) -> bool:
        return self.prefix_length([key]) == 1

    def version(self, key: str) -> int:
        """Content version of a published page, or -1 when the page is not published."""
        with self._lock:
            hint = self.backend.resolve([key])[0]
        return hint.content_version if hint.manifest_version >= 0 else -1

    def read(self, key: str, destination: np.ndarray) -> bool:
        """Copies the page into `destination`, which must hold exactly the page's bytes."""
        with self._lock:
            hint = self.backend.resolve([key])[0]
            if hint.manifest_version < 0 and not self._held_by_source(key):
                return False
            version = hint.content_version if hint.content_version >= 0 else REGISTERED_VERSION
            reference = ObjectRef(key, version)
            local = hint.locality == Locality.LOCAL
        if not local and not self._materialize([reference]):
            return False
        with self._lock:
            status, lease = self.backend.acquire_read(reference, reference.content_version)
            if status != Status.OK:
                return False
            status, binding = self.backend.bind(lease, Access.READ)
            if status != Status.OK:
                self.backend.release(lease)
                return False
            layout = RowLayout.linear(1, destination.size)
            completion = self.backend.gather_rows(binding, layout, layout,
                                                  GatherPlan(next(self._epochs), np.zeros((1, 3), dtype=np.int64)),
                                                  destination, 1)
            self.backend.release(lease)
            return completion.terminal == Terminal.OK

    def write(self, key: str, payload: np.ndarray) -> bool:
        """Commits and publishes one page; a page published by another writer counts as success.

        With a source the worker takes the page first: a page is published here only once the worker holds
        it, so the store can drop it from the window and read it back later.
        """
        with self._lock:
            if self.exists_unlocked(key):
                return True
            data = np.ascontiguousarray(payload, dtype=np.uint8)
            if self.source is not None and not self.source.write(key, data):
                return False
            status, lease = self.backend.begin_write(WriteIntent(key, key, "kv", int(data.size), True, 0, 0))
            if status != Status.OK:
                return False
            receipt = self._commit(lease, data)
            if receipt is None:
                self.backend.abort(lease)
                return self.exists_unlocked(key)
            status, _ = self.backend.publish_manifest(
                Manifest(key, self.compatibility_id, 0, (ShardRef(key, receipt.content_version, int(data.size), 0),)),
                AckLevel.OWNER)
            return status in (Status.OK, Status.CONFLICT)

    def exists_unlocked(self, key: str) -> bool:
        return self.backend.resolve([key])[0].manifest_version >= 0

    def _commit(self, lease, data: np.ndarray):
        status, binding = self.backend.bind(lease, Access.WRITE)
        if status != Status.OK:
            return None
        layout = RowLayout.linear(1, data.size)
        completion = self.backend.write_blocks(binding, layout, layout, [WriteRange(0, 0, 0, 1)], data)
        if completion.terminal != Terminal.OK:
            return None
        status, receipt = self.backend.commit(lease, int(data.size), 0, AckLevel.OWNER)
        return receipt if status == Status.OK else None

    def _held_by_source(self, key: str) -> bool:
        return self.source is not None and self.source.published([key])[0]

    def _materialize(self, references: Sequence[ObjectRef]) -> bool:
        """Fetches pages that are not local. The fetch hook runs outside the lock."""
        results = self._issue(references)
        failed = [status for _, status in results if status not in (Status.OK, Status.PENDING)]
        waiting = [reference for reference, status in results if status == Status.PENDING]
        if failed or not waiting:
            return not failed
        if self.fetch is None:
            return False
        self.fetch(waiting)
        with self._lock:
            return all(status == Status.OK for status in self.backend.poll_prefetch(len(waiting)))

    def _issue(self, references: Sequence[ObjectRef]) -> list:
        """One prefetch for all the pages; those the store has never held are registered by the fetch hook first."""
        with self._lock:
            hints = self.backend.resolve([reference.key for reference in references])
        unknown = [reference for reference, hint in zip(references, hints)
                   if hint.locality == Locality.MISSING or hint.content_version != reference.content_version]
        if unknown and self.fetch is not None:
            self.fetch(unknown)
        with self._lock:
            return self.backend.prefetch(list(references), self.byte_budget)
