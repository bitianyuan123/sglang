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

    def defer(self):
        jitter = 0.75 + int(self.ticket[-2:], 16) / 1020
        self.retry_at = time.monotonic() + self.delay * jitter
        self.delay = min(1, 2 * self.delay)


class DataSystemPDHandoff:
    def __init__(self, coord, secret, timeout=120, *, namespace="hisparse"):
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

    def ticket(self, req):
        c = self.coord
        if not req.bootstrap_host or req.bootstrap_room is None:
            raise ValueError("DataSystem handoff requires a unique PD bootstrap room")
        context = (
            "sglang-dsa-handoff-v1",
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
        skip = (length - 1) // self.coord.page_size * self.coord.page_size
        key = self.key(req)
        if (
            key not in self.receivers
            and self.coord.mem_pool_host.available_size() >= self.coord.page_size
        ):
            self.receivers[key] = (
                self.ticket(req),
                secrets.token_hex(32),
                skip,
            )
        return self.coord.page_size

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

    def publish(self, req):
        c = self.coord
        ticket = self.ticket(req)
        existing = self.senders.get(self.key(req))
        if existing is not None:
            if existing.ticket != ticket:
                raise CommitConflict("PD attempt changed after its snapshot was sealed")
            return
        length = len(req.origin_input_ids)
        logical = c.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :length].long()
        physical = c.mem_pool_device.translate_loc_from_full_to_hisparse_device(logical)
        logical = logical.tolist()
        keys = c._prefix_keys(req, length)
        state = c._new_state(req.rid)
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
            private = {}
            for start in range(len(shared) * c.page_size, length, c.page_size):
                page = start // c.page_size
                for layer in c.kv_layers:
                    private[f"{page}/kv{layer}"] = state.pages[layer, page][1]
                rows = logical[start : start + c.page_size]
                pairs = list(zip(rows, range(len(rows))))
                for layer, tensor in c.index_layers.items():
                    layout = self._index_layout(tensor)
                    name = f"{page}/index{layer}"
                    private[name] = state.transfer.write(
                        name, tensor, layout, layout, pairs, layout.page_bytes
                    )
        except DrainError:
            c._undrained_holds.append(state)
            raise
        except BaseException:
            state.close()
            raise
        self.senders[self.key(req)] = _Offer(
            ticket, state, time.monotonic() + self.timeout
        )
        try:
            state.owner.seal_handoff(
                ticket, private, {"length": length, "public": shared}
            )
        except CommitConflict:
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
        except (RuntimeError, OSError) as exc:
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
        status = self.coord.store.handoff_status(offer.ticket)
        if status in ("missing", "offered") and (
            offer.failed or time.monotonic() >= offer.deadline
        ):
            try:
                cancelled = offer.state.owner.cancel_handoff(offer.ticket)
            except ValueError:
                if status != "missing":
                    raise
                offer.state.close()
                return "failed"
            if cancelled:
                status = "cancelled"
        if status in ("acked", "cancelled", "aborted"):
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
                    receipt.claim = self.coord.store.claim_handoff(
                        receipt.ticket, receipt.nonce
                    )
                    receipt.error = "cancelled before import"
                except (KeyError, CommitConflict):
                    del self.detached[key]
                    continue
                except (OSError, RuntimeError):
                    receipt.defer()
                    continue
            if self._finish(receipt):
                try:
                    if receipt.state:
                        receipt.state.close()
                except (OSError, RuntimeError):
                    receipt.defer()
                    continue
                del self.detached[key]

    def _finish(self, receipt):
        if receipt.cache_transfer is not None:
            receipt.cache_transfer.discard_host_cache()
            receipt.cache_transfer = None
        try:
            if receipt.error is None:
                receipt.claim.ack()
            else:
                receipt.claim.abort()
        except CommitConflict:
            try:
                status = self.coord.store.handoff_status(receipt.ticket)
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

    def accept(self, req):
        key = self.key(req)
        if key not in self.receivers:
            return True, None
        c = self.coord
        ticket, nonce, _ = self.receivers[key]
        slot = req.kv.req_pool_idx
        receipt = self.receipts.get(key)
        if receipt:
            if time.monotonic() < receipt.retry_at:
                return False, None
            if receipt.claim is not None:
                return self._confirm(key, receipt, slot)
        if slot in c.requests:
            raise RuntimeError("DataSystem request slot already occupied")
        if receipt is None:
            receipt = self.receipts[key] = _Receipt(ticket, nonce)
        try:
            receipt.claim = c.store.claim_handoff(ticket, nonce)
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
                claim.metadata["length"] != length
                or not isinstance(keys, list)
                or keys != c._prefix_keys(req, length)[: len(keys)]
            ):
                raise ValueError("incompatible DataSystem handoff metadata")
            private_start = len(keys) * c.page_size
            expected = {
                f"{start // c.page_size}/{role}"
                for start in range(private_start, length, c.page_size)
                for role in c.shards
            }
            if set(claim.shards) != expected:
                raise ValueError("incomplete DataSystem private snapshot")
            logical = c.req_to_token_pool.req_to_token[slot, :length].tolist()
            with ExitStack() as releasing:
                state.holds = c._retain_prefix(keys, releasing) if keys else []
                releasing.pop_all()
            if len(state.holds) != len(keys):
                raise KeyError("missing DataSystem snapshot dependency")
            for page, hold in enumerate(state.holds):
                start = page * c.page_size
                c._restore_index(hold, logical[start : start + c.page_size], req.rid)
                for layer in c.kv_layers:
                    state.pages[layer, page] = c.transfer, hold[f"kv{layer}"]
            transfer = c.transfer.for_store(claim.store)
            if getattr(transfer, "host_cache", None) is not None:
                receipt.cache_transfer = transfer
            for start in range(private_start, length, c.page_size):
                page = start // c.page_size
                for layer in c.kv_layers:
                    name = f"{page}/kv{layer}"
                    ref = claim.shards[name]
                    if ref.size != c.row_layout.page_bytes:
                        raise ValueError("incompatible private KV page")
                    with claim.store.acquire_read(ref) as lease:
                        payload = bytes(lease.view)
                    state.pages[layer, page] = (
                        state.transfer,
                        state.owner.put(name, payload),
                    )
                rows = logical[start : start + c.page_size]
                pairs = list(enumerate(rows))
                for layer, tensor in c.index_layers.items():
                    layout = self._index_layout(tensor)
                    ref = claim.shards[f"{page}/index{layer}"]
                    if ref.size != layout.page_bytes:
                        raise ValueError("incompatible private indexer page")
                    transfer.gather(
                        ref, tensor, layout, layout, pairs, request_id=req.rid
                    )
            state.length = state.pd_prefix_len = length
            state.handoff_key = self.key(req)
        except DrainError:
            c._undrained_holds.append(receipt)
            raise
        except (BufferError, KeyError, RuntimeError, OSError, ValueError) as exc:
            receipt.error = f"DataSystem private snapshot import failed: {exc}"
        return self._confirm(key, receipt, slot)
