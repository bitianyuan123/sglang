"""Single-rank P/D snapshot ownership for DataSystem-backed DSA."""

import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from hisparse_onload import DrainError, RowLayout, Segment
from hisparse_onload.batch_groups import gather_scoped
from hisparse_onload.extents import extent_pages, public_pages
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
    reader: object = None
    public: ExitStack = field(default_factory=ExitStack)
    index_release: object = None
    kv_release: object = None
    adopted: object = None
    pending: list = field(default_factory=list)

    def _remember_refs(self, cause):
        while cause is not None:
            if hasattr(cause, "logical_ref"):
                self.pending.append(cause.logical_ref)
            cause = cause.__context__

    def retain_public(self, snapshot, keys):
        try:
            return self.public.enter_context(snapshot.retain_group(keys))
        except RuntimeError as error:
            self._remember_refs(error)
            raise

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
            self._remember_refs(error)
            raise


@dataclass
class _ProducerPrefix:
    snapshot: object
    pages: list = field(default_factory=list)

    def retain(self, state, store, keys):
        if any(self.snapshot[key] is None for key in keys):
            self.snapshot = store.resolve_snapshot(keys)
        owner = _History()
        state.holds.append(owner)
        retained = owner.retain_public(self.snapshot, keys)
        if any(
            retained[key] != page for key, page in zip(keys, self.pages, strict=True)
        ):
            raise CommitConflict("DataSystem published prefix changed during handoff")


class DataSystemPDHandoff:
    def __init__(
        self, coord, secret, timeout=120, *, namespace="hisparse", mode="copy"
    ):
        if mode not in ("copy", "adopt"):
            raise ValueError("invalid DataSystem handoff mode")
        self.adopt = mode == "adopt"
        self.extent_pages = extent_pages() if self.adopt else 1
        self.public_limit = public_pages() if self.adopt else None
        self.extent_protocol = self.extent_pages > 1 or self.public_limit is not None
        self.index_batch = int(os.getenv("HISPARSE_PD_INDEX_BATCH", "128"))
        if not 1 <= self.index_batch <= 1024:
            raise ValueError("HISPARSE_PD_INDEX_BATCH must be in [1, 1024]")
        batching = os.getenv("HISPARSE_PD_PUBLIC_BATCH", "1")
        if batching not in ("0", "1"):
            raise ValueError("HISPARSE_PD_PUBLIC_BATCH must be 0 or 1")
        self.batch_public = self.adopt and batching == "1"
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
        if self.extent_protocol:
            context += ("sglang-dsa-extents-v3", self.extent_pages, self.public_limit)
        return hmac.new(
            self.secret,
            json.dumps(context, separators=(",", ":")).encode(),
            hashlib.sha256,
        ).hexdigest()

    def _metadata(self, length, keys, public):
        result = {"length": length, "public": keys}
        if self.adopt:
            digest = hashlib.sha256()
            encode = json.JSONEncoder(sort_keys=True, separators=(",", ":")).encode
            roles = sorted(self.coord.shards)
            for page in public:
                if page.keys() != self.coord.shards:
                    raise ValueError("incomplete DataSystem public roles")
                for role in roles:
                    digest.update(encode([role, page[role].to_dict()]).encode())
            result.update(
                schema="sglang-dsa-adopt-v2",
                page_rows=self.coord.page_size,
                tail_rows=length % self.coord.page_size,
                public_digest=digest.hexdigest(),
            )
            if self.extent_protocol:
                result.update(
                    schema="sglang-dsa-extents-v3",
                    extent_pages=self.extent_pages,
                    public_limit=self.public_limit,
                )
        return result

    def _prefix_keys(self, req, length):
        if self.public_limit is not None:
            length = min(length, self.public_limit * self.coord.page_size)
        return self.coord._prefix_keys(req, length)

    def _private_extents(self, length, first):
        full, tail = divmod(length, self.coord.page_size)
        for page in range(first, full, self.extent_pages):
            yield page, min(self.extent_pages, full - page)
        if tail:
            yield full, 1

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

    def _write_indexes(self, state, first, logical):
        c = self.coord
        layouts = {
            layer: self._index_layout(tensor)
            for layer, tensor in c.index_layers.items()
        }

        def entries():
            for start in range(first, len(logical), c.page_size):
                page = start // c.page_size
                rows = logical[start : start + c.page_size]
                pairs = list(zip(rows, range(len(rows))))
                for layer, layout in layouts.items():
                    name = f"{page}/index{layer}"
                    args = (
                        name,
                        c.index_layers[layer],
                        layout,
                        layout,
                        pairs,
                        layout.page_bytes,
                    )
                    yield name, state.transfer, args, {}

        size = max(layout.page_bytes for layout in layouts.values())
        return c._write_pipeline.write_entries(state.transfer, entries(), size)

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
        keys = self._prefix_keys(req, length)
        state = c._new_state(req.rid, producer=True)
        try:
            prefix = (
                _ProducerPrefix(c.store.resolve_snapshot(keys))
                if keys and self.batch_public
                else None
            )
            c._write_rows(
                state,
                0,
                physical.tolist(),
                c.kv_layers,
                keys=keys,
                logical_rows=logical,
                pd_prefix=prefix,
                pd_extent_pages=self.extent_pages,
            )
            public = prefix.pages if prefix is not None else state.holds
            shared = keys[: len(public)]
            if prefix is not None and shared:
                begin = time.monotonic_ns()
                prefix.retain(state, c.store, shared)
                self.stats.update(
                    public_retain_groups=1,
                    public_retain_pages=len(shared),
                    public_retain_ns=time.monotonic_ns() - begin,
                )
            private = {}
            first = len(shared) * c.page_size
            for page, _ in self._private_extents(length, len(shared)):
                for layer in c.kv_layers:
                    private[f"{page}/kv{layer}"] = state.pages[layer, page][1]
            self.stats.update(private_kv_objects_written=len(private))
            if first < length and c.index_layers:
                begin = time.monotonic_ns()
                private.update(self._write_indexes(state, first, logical))
                self.stats.update(index_write_ns=time.monotonic_ns() - begin)
            metadata = self._metadata(length, shared, public)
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
            snapshot = c.store.resolve_snapshot(keys)
            looked_up = time.monotonic_ns()
            retained = history.retain_public(snapshot, keys)
            public = [retained[key] for key in keys]
            self.stats.update(
                public_resolve_ns=looked_up - started,
                public_pin_ns=time.monotonic_ns() - looked_up,
            )
        elif keys:
            public = c._retain_prefix(keys, history.public)
            if len(public) != len(keys):
                raise KeyError("missing DataSystem snapshot dependency")
        pinned = time.monotonic_ns()
        if claim.metadata != self._metadata(length, keys, public):
            raise ValueError("handoff layout or public manifest changed")
        checked = time.monotonic_ns()
        pages = (length + c.page_size - 1) // c.page_size
        pipeline = self.adopt and getattr(c.transfer, "pd_pipeline", False)
        sources, copies = [], []
        private = tuple(self._private_extents(length, len(public)))
        layouts = {}
        for page, width in private:
            if width == 1:
                continue
            if width not in layouts:
                layouts[width] = RowLayout.linear(
                    c.page_size * width, c.item_size_bytes
                )
            binding = page, layouts[width]
            for sibling in range(page, page + width):
                state.pd_extents[sibling] = binding
        copy_ns = private_bytes = 0
        for layer in c.kv_layers:
            role = f"kv{layer}"
            for page, shards in enumerate(public):
                ref = shards[role]
                if ref.size != c.row_layout.page_bytes:
                    raise ValueError("incompatible DataSystem KV page")
                sources.append((c.store, ref))
                state.pages[layer, page] = c.transfer, ref
            for page, width in private:
                ref = claim.shards[f"{page}/{role}"]
                if ref.size != width * c.row_layout.page_bytes:
                    raise ValueError("incompatible DataSystem KV page")
                if self.extent_protocol:
                    count = min(width * c.page_size, length - page * c.page_size)
                    if ref.op_id != f"page{page}_0_{count}{role}":
                        raise ValueError("DataSystem KV extent role changed")
                if self.adopt:
                    sources.append((reader.store, ref))
                    private_bytes += ref.size
                    binding = reader, ref
                    for sibling in range(page, page + width):
                        state.pages[layer, sibling] = binding
                    if (page + width) * c.page_size > length:
                        state.pd_tail[layer] = binding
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
        pending = self._load_indexes(
            state, claim, public, logical, sources if pipeline else None
        )
        loaded = time.monotonic_ns()
        if pending is not None:
            (history.kv_release,) = pending.finish()
            self.stats.update(
                pipeline_admissions=1, pipeline_wait_ns=time.monotonic_ns() - loaded
            )
        else:
            history.kv_release = c.transfer.retain_scoped_reads(sources)
        if copies:
            state.transfer.prepare_reads(copies, origin="history")
        self.stats.update(
            public_pages=len(public),
            private_pages=pages - len(public),
            private_kv_objects=len(private) * len(c.kv_layers),
            packed_logical_pages=len(state.pd_extents) * len(c.kv_layers),
            private_kv_referenced_bytes=private_bytes,
            private_kv_copy_bytes=0,
            private_kv_copy_ns=copy_ns,
            public_validation_ns=checked - pinned,
            local_page_table_ns=resolved - checked - copy_ns,
            resolve_ns=resolved - started - copy_ns,
            index_import_ns=loaded - resolved,
            prepare_ns=time.monotonic_ns() - loaded,
        )

    def _load_indexes(self, state, claim, public, logical, pregrant):
        c, history = self.coord, state.pd_history
        staging = getattr(c.transfer.pull, "staging", None)
        budget = c.store.window_bytes
        if staging is not None:
            budget = min(budget, staging.nbytes)
        pending = []
        used = 0
        ticket = None

        def flush():
            nonlocal ticket
            started = time.monotonic_ns()
            history.index_release = c.transfer.retain_scoped_reads(
                (tx.store, item[0]) for tx, _, item in pending
            )
            admitted = time.monotonic_ns()
            launch = admitted
            if ticket is None and pregrant:
                ticket = c.transfer.begin_read_groups([pregrant])
                history.kv_release = ticket.close
                launch = time.monotonic_ns()
            if c.transfer.join_client_reads and len(c.index_layers) > 1:
                pending.sort(key=lambda item: id(item[2][1]))
            gather_scoped(pending)
            imported = time.monotonic_ns()
            history.drop_index()
            self.stats.update(
                index_batches=1,
                index_entries=len(pending),
                index_prepare_ns=admitted - started,
                pipeline_launch_ns=launch - admitted,
                index_gather_ns=imported - launch,
                index_release_ns=time.monotonic_ns() - imported,
            )
            pending.clear()

        layouts = {}
        for start in range(0, len(logical), c.page_size):
            page = start // c.page_size
            rows = logical[start : start + c.page_size]
            if page < len(public):
                transfer = c.transfer
                items = c._index_reads(public[page], rows)
            else:
                transfer = history.reader
                items = self._private_indexes(claim, page, rows, layouts)
            for item in items:
                size = item[0].size
                if size != item[2].page_bytes or size > budget:
                    raise ValueError(
                        "incompatible indexer page or insufficient read window"
                    )
                if pending and (
                    used + size > budget or len(pending) == self.index_batch
                ):
                    flush()
                    used = 0
                pending.append((transfer, state.request_id, item))
                used += size
        if pending:
            flush()
        return ticket

    def _private_indexes(self, claim, page, rows, layouts):
        pairs = list(enumerate(rows))
        for layer, tensor in self.coord.index_layers.items():
            if layer not in layouts:
                layouts[layer] = self._index_layout(tensor)
            layout = layouts[layer]
            role = f"{page}/index{layer}"
            ref = claim.shards[role]
            if self.extent_protocol and ref.op_id != role:
                raise ValueError("DataSystem indexer role changed")
            yield ref, tensor, layout, layout, pairs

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
                or keys != self._prefix_keys(req, length)[: len(keys)]
            ):
                raise ValueError("incompatible DataSystem handoff metadata")
            private_start = len(keys) * c.page_size
            private_pages = len(range(private_start, length, c.page_size))
            full, tail = divmod(length, c.page_size)
            kv_objects = len(range(len(keys), full, self.extent_pages)) + bool(tail)
            if len(claim.shards) != (
                kv_objects * len(c.kv_layers) + private_pages * len(c.index_layers)
            ):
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
