# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project
"""Split one recorded miss plan by page readiness. No torch: arrays in, arrays out.

A swap-in kernel records, per request row, the host rows it could not serve from the device buffer and
the hot slot each one received. When some pages are still on their way, only the rows whose page is
readable may be replayed now; the rest keep their slot and wait. Order inside a request row is preserved
in both parts, so a replay of either part keeps the kernel's pairing between a host row and its slot.
"""
from __future__ import annotations

from typing import Callable, Tuple

import numpy as np


def split_miss_plan(
    miss_src: np.ndarray,
    miss_dst: np.ndarray,
    miss_count: np.ndarray,
    readable,
    page_size: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (ready_src, ready_dst, ready_count, pending_src, pending_dst, pending_count).

    `readable` is either the set of host pages that can be read now (with `page_size` rows per page), or a
    callable that maps the host-row array to a boolean array of the same shape.
    """
    count = np.asarray(miss_count, dtype=np.int64)
    valid = np.arange(miss_src.shape[1])[None, :] < count[:, None]
    if callable(readable):
        ready = valid & np.asarray(readable(miss_src), dtype=bool)
    else:
        ready = valid & np.isin(miss_src // page_size, np.asarray(sorted(readable), dtype=np.int64))
    pending = valid & ~ready

    def compact(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        order = np.argsort(~mask, axis=1, kind="stable")
        return (np.take_along_axis(miss_src, order, axis=1), np.take_along_axis(miss_dst, order, axis=1),
                mask.sum(axis=1).astype(np.int32))

    return (*compact(ready), *compact(pending))
