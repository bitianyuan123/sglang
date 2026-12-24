"""Single-rank P/D snapshot ownership for DataSystem-backed DSA."""

import hashlib
import hmac
import json
import logging
import secrets
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from hisparse_onload import DrainError, RowLayout, Segment
from hisparse_onload.batch_groups import gather_scoped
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
    slot: int
    claim: object = None
    state: object = None
    error: str | None = None
    retry_at: float = 0
    delay: float = 0.01

    def defer(self):
        jitter = 0.75 + int(self.ticket[-2:], 16) / 1020
        self.retry_at = time.monotonic() + self.delay * jitter
        self.delay = min(1, 2 * self.delay)


@dataclass
class _History:
    reader: object
    public: ExitStack = field(default_factory=ExitStack)
    index_release: object = None
    kv_release: object = None
    adopted: object = None
    pending: list = field(default_factory=list)

    def drop_index(self):
        if self.index_release is not None:
            self.index_release()
            self.index_release = None

    def drop_reader(self):
        if self.reader is not None:
            self.reader.discard_host_cache()
            self.reader = None

    def release(self):
        self.drop_index()
        if self.kv_release is not None:
            self.kv_release()
            self.kv_release = None
        self.drop_reader()
        if self.adopted is not None:
            self.adopted.release()
            self.adopted = None
        while self.pending:
            self.pending[-1].release()
            self.pending.pop()
        try:
            self.public.close()
        except RuntimeError as error:
            cause = error
            while cause is not None:
                if hasattr(cause, "logical_ref"):
                    self.pending.append(cause.logical_ref)
                cause = cause.__context__
            raise


class DataSystemPDHandoff:
    def __init__(
        self, coord, secret, timeout=120, *, namespace="hisparse", mode="copy"
    ):
        if mode not in ("copy", "adopt"):
            raise ValueError("invalid DataSystem handoff mode")
        self.adopt = mode == "adopt"
        self.stats = Counter()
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
        if self.adopt and (
            req.input_embeds is not None
            or req.multimodal_inputs is not None
            or req.positional_embed_overrides is not None
            or req.session is not None
            or req.is_dllm()
        ):
            raise ValueError("adoption requires a stateless token prompt")
        context = (
            "sglang-dsa-adopt-v2" if self.adopt else "sglang-dsa-handoff-v1",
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

    def _metadata(self, length, keys, public):
        result = {"length": length, "public": keys}
        if self.adopt:
            digest = hashlib.sha256()
            for page in public:
                if set(page) != self.coord.shards:
                    raise ValueError("incomplete DataSystem public roles")
                for role in sorted(page):
                    digest.update(
                        json.dumps(
                            [role, page[role].to_dict()],
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode()
                    )
            result.update(
                schema="sglang-dsa-adopt-v2",
                page_rows=self.coord.page_size,
                tail_rows=length % self.coord.page_size,
                public_digest=digest.hexdigest(),
            )
        return result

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
        state = c._new_state(req.rid, producer=True)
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
            metadata = self._metadata(length, shared, state.holds)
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
            start = time.monotonic_ns()
            state.owner.seal_handoff(ticket, private, metadata)
            self.stats.update(published=1, seal_ns=time.monotonic_ns() - start)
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
        accepted = ("adopted", "released") if self.adopt else ("acked",)
        if status not in (*accepted, "cancelled", "aborted"):
            return "pending"
        offer.state.owner.finish_handoff(offer.ticket)
        offer.state.release_holds()
        return "acked" if status in accepted else "failed"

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
        try:
            if receipt.error is not None:
                if receipt.state is not None and receipt.state.pd_history is not None:
                    receipt.state.pd_history.release()
                    receipt.state.pd_history = None
                receipt.claim.abort()
            elif self.adopt:
                history = receipt.state.pd_history
                start = time.monotonic_ns()
                history.adopted = receipt.claim.adopt()
                self.stats.update(adoptions=1, adopt_ns=time.monotonic_ns() - start)
            else:
                receipt.state.pd_history.drop_reader()
                receipt.claim.ack()
        except DrainError:
            self.coord._undrained_holds.append(receipt)
            raise
        except (CommitConflict, KeyError, ValueError, PermissionError) as exc:
            if self.adopt and receipt.error is None:
                if not receipt.claim.adoption_pending:
                    receipt.error = f"DataSystem adoption rejected: {exc}"
                receipt.defer()
                return False
            try:
                status = self.coord.store.handoff_status(receipt.ticket)
            except (OSError, RuntimeError):
                status = "unknown"
            if status in ("acked", "aborted", "cancelled"):
                if (status != "acked" or self.adopt) and receipt.error is None:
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
        if slot != receipt.slot or slot in self.coord.requests:
            receipt.error = "DataSystem destination slot changed during handoff"
        if receipt.error is None:
            self.coord.requests[slot] = receipt.state
        elif receipt.state is not None:
            receipt.state.close()
        del self.receipts[key], self.receivers[key]
        return True, receipt.error

    def _admit_history(self, state, claim, keys, length, logical):
        c = self.coord
        if self.adopt and not callable(getattr(claim, "adopt", None)):
            raise TypeError("SDK does not support DataSystem handoff adoption")
        if len(logical) != length or min(logical) < 0 or len(set(logical)) != length:
            raise ValueError("incomplete or overlapping local indexer destinations")
        started = time.monotonic_ns()
        reader = c.transfer.for_store(claim.store)
        history = state.pd_history = _History(reader)
        public = []
        if keys and self.adopt:
            resolved = c.store.resolve_snapshot(keys)
            retained = history.public.enter_context(resolved.retain_group(keys))
            public = [retained[key] for key in keys]
        elif keys:
            public = c._retain_prefix(keys, history.public)
            if len(public) != len(keys):
                raise KeyError("missing DataSystem snapshot dependency")
        if claim.metadata != self._metadata(length, keys, public):
            raise ValueError("handoff layout or public manifest changed")
        pages = (length + c.page_size - 1) // c.page_size
        sources, copies = [], []
        copy_ns = 0
        for page in range(pages):
            start = page * c.page_size
            shared = page < len(public)
            transfer = c.transfer if shared else reader

            for layer in c.kv_layers:
                role = f"kv{layer}"
                ref = public[page][role] if shared else claim.shards[f"{page}/{role}"]
                if ref.size != c.row_layout.page_bytes:
                    raise ValueError("incompatible DataSystem KV page")
                if shared or self.adopt:
                    sources.append((transfer.store, ref))
                    state.pages[layer, page] = transfer, ref
                    if start + c.page_size > length:
                        state.pd_tail[layer] = transfer, ref
                else:
                    begin = time.monotonic_ns()
                    with claim.store.acquire_read(ref) as lease:
                        payload = bytes(lease.view)
                    copied = state.owner.put(f"{page}/{role}", payload)
                    copies.append(copied)
                    state.pages[layer, page] = state.transfer, copied
                    self.stats.update(private_kv_copy_bytes=ref.size)
                    copy_ns += time.monotonic_ns() - begin
        resolved = time.monotonic_ns()
        self._load_indexes(state, claim, public, logical)
        loaded = time.monotonic_ns()
        history.kv_release = c.transfer.retain_scoped_reads(sources)
        if copies:
            state.transfer.prepare_reads(copies, origin="history")
        self.stats.update(
            public_pages=len(public),
            private_pages=pages - len(public),
            private_kv_referenced_bytes=sum(
                ref.size for scope, ref in sources if scope is claim.store
            ),
            private_kv_copy_bytes=0,
            private_kv_copy_ns=copy_ns,
            resolve_ns=resolved - started - copy_ns,
            index_import_ns=loaded - resolved,
            prepare_ns=time.monotonic_ns() - loaded,
        )

    def _load_indexes(self, state, claim, public, logical):
        c, history = self.coord, state.pd_history
        staging = getattr(c.transfer.pull, "staging", None)
        budget = c.store.window_bytes
        if staging is not None:
            budget = min(budget, staging.nbytes)
        pending = []
        used = 0

        def flush():
            history.index_release = c.transfer.retain_scoped_reads(
                (tx.store, item[0]) for tx, _, item in pending
            )
            gather_scoped(pending)
            history.drop_index()
            self.stats.update(index_batches=1)
            pending.clear()

        for start in range(0, len(logical), c.page_size):
            page = start // c.page_size
            rows = logical[start : start + c.page_size]
            if page < len(public):
                transfer = c.transfer
                items = c._index_reads(public[page], rows)
            else:
                transfer = history.reader
                items = self._private_indexes(claim, page, rows)
            for item in items:
                size = item[0].size
                if size != item[2].page_bytes or size > budget:
                    raise ValueError(
                        "incompatible indexer page or insufficient read window"
                    )
                if pending and (used + size > budget or len(pending) == 128):
                    flush()
                    used = 0
                pending.append((transfer, state.request_id, item))
                used += size
        if pending:
            flush()

    def _private_indexes(self, claim, page, rows):
        pairs = list(enumerate(rows))
        for layer, tensor in self.coord.index_layers.items():
            layout = self._index_layout(tensor)
            yield claim.shards[f"{page}/index{layer}"], tensor, layout, layout, pairs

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
            if receipt.slot != slot or slot in c.requests:
                self.cancel_receiver(key)
                return True, "DataSystem destination slot changed during handoff"
            if receipt.claim is not None:
                return self._confirm(key, receipt, slot)
        if slot in c.requests:
            raise RuntimeError("DataSystem request slot already occupied")
        if receipt is None:
            receipt = self.receipts[key] = _Receipt(ticket, nonce, slot)
        try:
            begin = time.monotonic_ns()
            receipt.claim = c.store.claim_handoff(ticket, nonce)
            self.stats.update(claims=1, claim_ns=time.monotonic_ns() - begin)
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
                ticket != self.ticket(req)
                or type(claim.metadata["length"]) is not int
                or claim.metadata["length"] != length
                or length != len(req.origin_input_ids)
                or length <= 0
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
            self._admit_history(state, claim, keys, length, logical)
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
            receipt.error = f"DataSystem private snapshot import failed: {exc}"
        return self._confirm(key, receipt, slot)
