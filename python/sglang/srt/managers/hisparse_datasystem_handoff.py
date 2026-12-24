"""Single-rank P/D snapshot ownership for DataSystem-backed DSA."""

import hashlib
import hmac
import json
import logging
import secrets
import time
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
from hisparse_onload import DrainError, RowLayout, Segment
from yr.datasystem.hisparse import CommitConflict

logger = logging.getLogger(__name__)


@dataclass
class _Offer:
    ticket: str
    state: object
    deadline: float
    last_check: float = 0.0
    failed: bool = False
    retry_delay: float = 0.01
    publication: tuple | None = None


@dataclass
class _Receipt:
    ticket: str
    nonce: str
    claim: object = None
    state: object = None
    error: str | None = None
    retry_at: float = 0
    delay: float = 0.01
    cache_transfer: object = None
    slot: int | None = None

    def defer(self):
        jitter = 0.75 + int(self.ticket[-2:], 16) / 1020
        self.retry_at = time.monotonic() + self.delay * jitter
        self.delay = min(1, 2 * self.delay)


class DataSystemPDHandoff:
    def __init__(
        self, coord, secret, timeout=120, *, namespace="hisparse", mode="copy"
    ):
        if mode not in ("copy", "adopt"):
            raise ValueError("pd_handoff_mode must be copy or adopt")
        self.mode = mode
        if not isinstance(secret, str) or len(bytes.fromhex(secret)) != 32:
            raise ValueError("pd_handoff_secret must contain 32 hexadecimal bytes")
        if not 0 < timeout <= 86400:
            raise ValueError("pd_handoff_timeout must be in (0, 86400] seconds")
        self.coord = coord
        self.namespace = namespace
        self.secret = bytes.fromhex(secret)
        self.timeout = timeout
        self.senders = {}
        self.receivers = {}
        self.receipts = {}
        self.detached = {}

    @staticmethod
    def key(req):
        return req.rid, req.bootstrap_host, req.bootstrap_port, req.bootstrap_room

    def _claim(self, ticket, nonce):
        store = self.coord.store
        if self.mode == "adopt":
            return store.claim_request(ticket, nonce)
        return store.claim_handoff(ticket, nonce)

    def _status(self, ticket):
        store = self.coord.store
        if self.mode == "adopt":
            return store.request_status(ticket)
        return store.handoff_status(ticket)

    def ticket(self, req):
        c = self.coord
        if not req.bootstrap_host or req.bootstrap_room is None:
            raise ValueError("DataSystem handoff requires a unique PD bootstrap room")
        context = (
            "sglang-dsa-request-v1"
            if self.mode == "adopt"
            else "sglang-dsa-handoff-v1",
            self.namespace,
            c.compatibility_id,
            req.bootstrap_host,
            req.bootstrap_port,
            req.bootstrap_room,
            req.cache_salt,
            req.extra_key,
            req.lora_id,
            req.bidir_prefix_len,
            hashlib.sha256(
                np.ascontiguousarray(req.origin_input_ids, dtype="<i8")
            ).hexdigest(),
            c.page_size,
            c.item_size_bytes,
            c.mem_pool_device.index_key_bytes_per_token,
            str(c.mem_pool_device.store_dtype),
            sorted(c.shards),
            sorted((i, t.stride(0), str(t.dtype)) for i, t in c.index_layers.items()),
        )
        return hmac.new(
            self.secret,
            json.dumps(context, separators=(",", ":")).encode(),
            hashlib.sha256,
        ).hexdigest()

    def prepare(self, req, length):
        page_size = self.coord.page_size
        # Both native senders require a page-aligned prefix, including full hits.
        skip = length if self.mode == "adopt" else length - 1
        skip = skip // page_size * page_size
        required = page_size if length != skip else 0
        key = self.key(req)
        if key not in self.receivers and (
            not required or self.coord.mem_pool_host.available_size() >= required
        ):
            self.receivers[key] = (
                self.ticket(req),
                secrets.token_hex(32),
                skip,
            )
        return required

    def _index_layout(self, tensor):
        c = self.coord
        size = tensor.stride(0) * tensor.element_size()
        key = c.mem_pool_device.index_key_bytes_per_token
        scale = size // c.page_size - key
        return RowLayout(
            c.page_size,
            size,
            (Segment(0, key, key), Segment(c.page_size * key, scale, scale)),
        )

    def _metadata(self, length, shared):
        c = self.coord
        return {
            "length": length,
            "public": shared,
            "sglang_dsa": {
                "schema": 1,
                "layout": c.compatibility_id,
                "page_rows": c.page_size,
                "row_bytes": c.item_size_bytes,
                "roles": sorted(c.shards),
                "private_start": len(shared) * c.page_size,
                "last_page_rows": (length - 1) % c.page_size + 1,
            },
        }

    def _private_pages(self, state, logical, first):
        c = self.coord
        if first == len(logical):
            return {}
        pages = range(first, len(logical), c.page_size)
        refs = {
            f"{start // c.page_size}/kv{layer}": state.pages[
                layer, start // c.page_size
            ][1]
            for start in pages
            for layer in c.kv_layers
        }
        layouts = {
            layer: self._index_layout(tensor)
            for layer, tensor in c.index_layers.items()
        }
        if not layouts:
            return refs

        if state.extent_pages > 1:
            for layer, layout in layouts.items():
                start = first
                while start < len(logical):
                    q = start // c.page_size
                    name = f"{q}/index{layer}"
                    n = state.extent_count(layout, len(logical) - start)
                    rows = logical[start : start + max(1, n) * c.page_size]
                    source = c.index_layers[layer]
                    if n > 1:
                        slices = state.write_extent(name, source, layout, rows, n)
                        for i, ref in zip(range(n), slices, strict=True):
                            refs[f"{q + i}/index{layer}"] = ref
                    else:
                        pairs = list(zip(rows, range(len(rows))))
                        refs[name] = state.transfer.write(
                            name, source, layout, layout, pairs, layout.page_bytes
                        )
                    start += len(rows)
            return refs

        def writes():
            for start in pages:
                rows = logical[start : start + c.page_size]
                pairs = list(zip(rows, range(len(rows))))
                for layer, layout in layouts.items():
                    name = f"{start // c.page_size}/index{layer}"
                    args = (
                        name,
                        c.index_layers[layer],
                        layout,
                        layout,
                        pairs,
                        layout.page_bytes,
                    )
                    yield name, state.transfer, args, {}

        largest = max(layout.page_bytes for layout in layouts.values())
        refs.update(c._write_pipeline.write_entries(state.transfer, writes(), largest))
        return refs

    def publish(self, req):
        c = self.coord
        ticket = self.ticket(req)
        existing = self.senders.get(self.key(req))
        if existing is not None:
            if existing.ticket != ticket:
                raise CommitConflict("PD attempt changed after its snapshot was sealed")
            if existing.publication is not None:
                c.store.publish_request(ticket, *existing.publication)
                existing.publication = None
            return
        length = len(req.origin_input_ids)
        logical = c.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :length].long()
        physical = c.mem_pool_device.translate_loc_from_full_to_hisparse_device(logical)
        logical = logical.tolist()
        keys = c._prefix_keys(req, length)
        state = c._new_state(req.rid)
        if self.mode == "adopt":
            state.extent_pages = getattr(c.store, "extent_pages", 1)
        try:
            c._write_rows(
                state,
                0,
                physical.tolist(),
                c.kv_layers,
                keys=keys,
                logical_rows=logical,
            )
            shared = keys[: len(state.holds)]
            private = self._private_pages(state, logical, len(shared) * c.page_size)
        except DrainError:
            c._undrained_holds.append(state)
            raise
        except BaseException:
            state.close()
            raise
        offer = self.senders[self.key(req)] = _Offer(
            ticket, state, time.monotonic() + self.timeout
        )
        try:
            if self.mode == "adopt":
                entries = {
                    f"{page}/{role}": (c.store, ref)
                    for page, hold in enumerate(state.holds)
                    for role, ref in hold.items()
                }
                entries.update(
                    {name: (state.owner.store, ref) for name, ref in private.items()}
                )
                offer.publication = (entries, self._metadata(length, shared))
                c.store.publish_request(ticket, *offer.publication)
                offer.publication = None
            else:
                state.owner.seal_handoff(
                    ticket, private, {"length": length, "public": shared}
                )
        except (CommitConflict, ValueError):
            # A ticket owned by an earlier producer must not be cancelled here.
            del self.senders[self.key(req)]
            state.close()
            raise

    def poll(self, req, native_failed):
        offer = self.senders.get(self.key(req))
        if offer is None:
            return "native"
        now = time.monotonic()
        first_failure = native_failed and not offer.failed
        offer.failed |= native_failed
        jitter = 0.75 + int(offer.ticket[-2:], 16) / 1020
        if not first_failure and now - offer.last_check < offer.retry_delay * jitter:
            return "pending"
        offer.last_check = now
        try:
            result = self._settle(offer)
        except (BufferError, RuntimeError, OSError) as exc:
            if offer.retry_delay == 0.01:
                logger.warning(
                    "DataSystem snapshot receipt lookup or retirement failed: %s", exc
                )
            offer.retry_delay = min(1, 2 * offer.retry_delay)
            return "pending"
        if result == "pending":
            offer.retry_delay = min(0.5, 2 * offer.retry_delay)
        else:
            del self.senders[self.key(req)]
        return result

    def _settle(self, offer):
        store = self.coord.store
        if offer.publication is not None:
            try:
                store.publish_request(offer.ticket, *offer.publication)
            except CommitConflict:
                offer.state.close()
                return "failed"
            offer.publication = None
        status = self._status(offer.ticket)
        if status in ("missing", "offered") and (
            offer.failed or time.monotonic() >= offer.deadline
        ):
            try:
                if self.mode == "adopt":
                    cancelled = store.cancel_request(offer.ticket)
                else:
                    cancelled = offer.state.owner.cancel_handoff(offer.ticket)
            except ValueError:
                if status != "missing":
                    raise
                offer.state.close()
                return "failed"
            if cancelled:
                status = "cancelled"
        if status in ("acked", "cancelled", "aborted"):
            if self.mode == "adopt":
                store.finish_request(offer.ticket)
                offer.state.close()
            else:
                offer.state.owner.finish_handoff(offer.ticket)
                offer.state.release_holds()
        else:
            return "pending"
        return "acked" if status == "acked" else "failed"

    def close(self):
        for key, offer in list(self.senders.items()):
            offer.failed = True
            if self._settle(offer) != "pending":
                del self.senders[key]
        if self.senders:
            raise RuntimeError(
                "DataSystem snapshot receiver has not drained; source retained"
            )
        for key in list(self.receivers):
            self.cancel_receiver(key)
        self.reap()
        if self.detached:
            raise RuntimeError("DataSystem receiver receipts still await confirmation")

    def cancel_receiver(self, key):
        self.receivers.pop(key, None)
        receipt = self.receipts.pop(key, None)
        if receipt is not None:
            self.detached[key] = receipt

    def reap(self):
        for key, receipt in list(self.detached.items()):
            if time.monotonic() < receipt.retry_at:
                continue
            if receipt.claim is None:
                try:
                    receipt.claim = self._claim(receipt.ticket, receipt.nonce)
                    receipt.error = "cancelled before import"
                except (KeyError, CommitConflict):
                    del self.detached[key]
                    continue
                except (BufferError, OSError, RuntimeError):
                    receipt.defer()
                    continue
            if self._finish(receipt):
                try:
                    if receipt.state:
                        receipt.state.close()
                except (BufferError, OSError, RuntimeError):
                    receipt.defer()
                    continue
                del self.detached[key]

    def _finish(self, receipt):
        try:
            if receipt.cache_transfer is not None:
                receipt.cache_transfer.discard_host_cache()
                receipt.cache_transfer = None
            if receipt.error is None:
                receipt.claim.ack()
            else:
                receipt.claim.abort()
        except CommitConflict:
            if self.mode == "adopt":
                raise
            try:
                status = self._status(receipt.ticket)
            except (OSError, RuntimeError):
                status = "unknown"
            if status in ("acked", "aborted", "cancelled"):
                if status != "acked" and receipt.error is None:
                    receipt.error = "DataSystem snapshot ownership was cancelled"
                return True
            receipt.defer()
            return False
        except (BufferError, OSError, RuntimeError):
            receipt.defer()
            return False
        return True

    def _confirm(self, key, receipt, slot):
        if not self._finish(receipt):
            return False, None
        if receipt.error is None:
            self.coord.requests[slot] = receipt.state
        elif receipt.state is not None:
            receipt.state.close()
        del self.receipts[key], self.receivers[key]
        return True, receipt.error

    def _index_reads(self, claim, logical, first):
        c = self.coord
        layouts = {
            layer: self._index_layout(tensor)
            for layer, tensor in c.index_layers.items()
        }
        for start in range(first, len(logical), c.page_size):
            page = start // c.page_size
            pairs = list(enumerate(logical[start : start + c.page_size]))
            for layer, tensor in c.index_layers.items():
                layout = layouts[layer]
                ref = claim.shards[f"{page}/index{layer}"]
                if ref.size != layout.page_bytes:
                    raise ValueError("incompatible handoff indexer page")
                yield ref, tensor, layout, layout, pairs

    def _install_pages(self, receipt, logical, first):
        if not receipt.claim.shards:
            return
        c = self.coord
        claim, state = receipt.claim, receipt.state
        for start in range(first, len(logical), c.page_size):
            for layer in c.kv_layers:
                ref = claim.shards[f"{start // c.page_size}/kv{layer}"]
                if ref.size != c.row_layout.page_bytes:
                    raise ValueError("incompatible handoff KV page")

        if self.mode == "adopt":
            transfer = state.inherited = c.transfer.for_store(claim.adopt())
        else:
            transfer = c.transfer.for_store(claim.store)
        receipt.cache_transfer = transfer
        transfer.gather_batch(
            self._index_reads(claim, logical, first),
            request_id=state.request_id,
        )
        transfer.discard_host_cache()
        receipt.cache_transfer = None
        if (
            state.inherited is not None
            and getattr(c.store, "native_read_prebind", "lazy") != "lazy"
        ):
            state.inherited.store.prepare_native_reads(
                f"{start // c.page_size}/kv{layer}"
                for start in reversed(range(first, len(logical), c.page_size))
                for layer in c.kv_layers
            )

        for start in range(first, len(logical), c.page_size):
            page = start // c.page_size
            for layer in c.kv_layers:
                name = f"{page}/kv{layer}"
                ref = claim.shards[name]
                if state.inherited is not None:
                    state.pages[layer, page] = state.inherited, ref
                else:
                    with claim.store.acquire_read(ref) as lease:
                        payload = bytes(lease.view)
                    state.pages[layer, page] = (
                        state.transfer,
                        state.owner.put(name, payload),
                    )

    def accept(self, req):
        key = self.key(req)
        if key not in self.receivers:
            return True, None
        c = self.coord
        ticket, nonce, _ = self.receivers[key]
        slot = req.kv.req_pool_idx
        receipt = self.receipts.get(key)
        if receipt:
            if receipt.slot != slot or slot in c.requests:
                self.cancel_receiver(key)
                return True, "DataSystem receiver slot changed during import"
            if time.monotonic() < receipt.retry_at:
                return False, None
            if receipt.claim is not None:
                return self._confirm(key, receipt, slot)
        if slot in c.requests:
            raise RuntimeError("DataSystem request slot already occupied")
        if receipt is None:
            receipt = self.receipts[key] = _Receipt(ticket, nonce, slot=slot)
        try:
            receipt.claim = self._claim(ticket, nonce)
        except (CommitConflict, KeyError, ValueError):
            del self.receipts[key]
            raise
        except (OSError, RuntimeError):
            receipt.defer()
            return False, None
        claim = receipt.claim
        try:
            state = receipt.state = c._new_state(req.rid)
            length = req.kv.kv_allocated_len
            keys = claim.metadata["public"]
            if (
                type(length) is not int
                or not 0 < length == len(req.origin_input_ids)
                or claim.metadata["length"] != length
                or not isinstance(keys, list)
                or keys != c._prefix_keys(req, length)[: len(keys)]
                or (
                    self.mode == "adopt"
                    and claim.metadata != self._metadata(length, keys)
                )
            ):
                raise ValueError("incompatible DataSystem handoff metadata")
            first = 0 if self.mode == "adopt" else len(keys) * c.page_size
            pages = range(first, length, c.page_size)
            if len(claim.shards) != len(pages) * len(c.shards) or any(
                f"{start // c.page_size}/{role}" not in claim.shards
                for start in pages
                for role in c.shards
            ):
                raise ValueError("incomplete DataSystem snapshot")
            logical = c.req_to_token_pool.req_to_token[slot, :length].tolist()
            if (
                len(logical) != length
                or len(set(logical)) != length
                or any(row < 0 for row in logical)
            ):
                raise ValueError("incomplete local DataSystem index mapping")
            if self.mode == "copy":
                with ExitStack() as releasing:
                    state.holds = c._retain_prefix(keys, releasing) if keys else []
                    releasing.pop_all()
                if len(state.holds) != len(keys):
                    raise KeyError("missing DataSystem snapshot dependency")
                c._bind_prefix(state, logical)
            self._install_pages(receipt, logical, first)
            state.length = state.pd_prefix_len = length
            state.handoff_key = self.key(req)
        except DrainError:
            c._undrained_holds.append(receipt)
            raise
        except (
            BufferError,
            KeyError,
            RuntimeError,
            OSError,
            TypeError,
            ValueError,
        ) as exc:
            receipt.error = f"DataSystem snapshot import failed: {exc}"
        return self._confirm(key, receipt, slot)
