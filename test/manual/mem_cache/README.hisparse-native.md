# HiSparse DataSystem page adapter

The normal coordinator remains the default. With a `datasystem` dictionary
in the HiSparse extra configuration, `coordinator_factory` constructs the
DataSystem coordinator. The model runner only passes configuration and graph
state. The coordinator owns the request-to-token, logical host and device
slot maps. It hands page I/O to `DataSystemPageSource` in
`python/sglang/srt/managers/hisparse_page_source.py`.

```text
new_request → private store scope and request page table
append(start, rows, tensors) → write or seal → pages, length → coordinator slot map
indexer → export_miss_plan → gather(requests, plan, layer) → device rows
drain writes → release request objects → close host cache → release_native_reads
```

Plans contain request slots, logical rows and device destinations. The
adapter validates them before transfer and groups reads across compatible
scopes. Prefix publication and P/D handoff remain under coordinator control.
If the device cannot drain, the worker must be restarted. A failed drain
cannot authorize reuse of an in-flight destination.

## Modes

Use the same DataSystem SDK and Worker build, the matching
`hisparse_onload` package, contiguous MLA rows and single-step CUDA DSA.
Configure `local` and `owner` as Worker A and Worker B, together with
`namespace`, `window_bytes` and `rh2d_mode="staged"`. Set
`native_read_mode="worker"` for A Worker submission or `"client"` for trusted
client submission. The latter requires distinct explicit endpoints and
`native_read_trusted=true`. Both use volatile DataSystem storage and packed
intervals. The default `"off"` retains the existing SDK read path.

Use `--disable-cuda-graph` for native READ. Local `mapped_history_bytes`
requires a dedicated same-Worker reader with native READ off. The optional
`HISPARSE_INDEXER_QUEUE=1` exports actual misses and does not change the
transport owner. An enabled queue alone does not establish graph safety.

## Private DeepSeek V4 C4 rows

For a separate DeepSeek V4 C4 pool, set `datasystem.c4_storage` to
`native` or `interleaved` in `--hisparse-config`. Enable HiSparse and disable
CUDA graphs, speculative decoding and radix caching. This path requires the
CUDA V4 pool with 64 compressed rows per 256-token page. It excludes unified
KV, the TRTLLM backend, mapped history, P/D and shared prefix publication.
The ordinary DSA path uses linear rows and rejects this setting.

The indexer supplies compressed positions to `swap_in_selected_pages`.
One row holds 576 value bytes and 8 scale bytes. The GPU always keeps separate
planes in a 37,440-byte page. DataSystem stores the same layout in `native`
mode, or 64 contiguous 584-byte records in `interleaved` mode. Writes pack
the two segments directly into their destination. A private request owns
its pages and optional extents through retirement.

Two independent switches default to 0.

* `HISPARSE_SGLANG_C4_TAIL=1` places the last incomplete prefill page in
  the existing `HISPARSE_PRIVATE_TAIL_BYTES` budget. This avoids committing
  an incomplete object and reading it back to append the next row. With no
  available space or a durable store the ordinary page path remains active.
  A complete page can use `HISPARSE_ASYNC_SEAL_DEPTH`. Readers continue to
  use the private bytes until the commit succeeds and the receipt is installed.
* `HISPARSE_SGLANG_C4_SLOTS=1` uses the same-step CPU lengths already
  advanced alongside the GPU lengths by `ScheduleBatch` to select sequences
  completing a group of four tokens. The previous compressed row is backed
  up when `(seq_len - 1) % 4 == 0`. Long sequences reuse one reserved device
  slot. The coordinator caches its physical index after the first lookup and
  reads the new bytes on every append. Short sequences retain per-row
  lookup. Allocation, replacement of the device table, clearing the page
  index and request release invalidate the cached location. Any future
  in-place relocation outside `alloc_device_buffer` must clear
  `RequestPages.reserved_row` before moving the slot. Keep this switch off
  where CPU lengths lag or an allocator can move slots without notifying
  the coordinator.

### Worker replay without model weights

From the SGLang checkout, point `FIELD_CONFIG` at a volatile staged DataSystem
configuration with standard integrity, packed reads and a Worker or trusted
Client route. The test uses a fresh namespace, lazy binding, two-page extents
and no commit-time binding. Keep the existing endpoint trust settings.

```bash
test -s "${FIELD_CONFIG:?set FIELD_CONFIG to the Worker JSON file}" || exit 1
export HISPARSE_DS_CONFIG="$FIELD_CONFIG" HISPARSE_PROFILE=1
export HISPARSE_READ_POLICY=exact HISPARSE_SCOPED_READS=1 HISPARSE_MERGE_TAILS=1
export HISPARSE_PRIVATE_TAIL_BYTES=1048576 HISPARSE_ASYNC_SEAL_DEPTH=4
export HISPARSE_NATIVE_INDEX=required HISPARSE_NATIVE_ROWS=required HISPARSE_NATIVE_ROWS_MIN=1
export HISPARSE_C4_STORAGE=interleaved HISPARSE_C4_DEVICE=cuda HISPARSE_C4_CYCLES=8
export HISPARSE_SGLANG_C4_TAIL=1 HISPARSE_SGLANG_C4_SLOTS=1
python -B test/manual/mem_cache/test_hisparse_datasystem_cpu.py \
  TestHostOnload.test_c4_private_worker_replay
```

Start with `HISPARSE_C4_DEVICE=cpu`, then repeat with `cuda`. Without
`HISPARSE_DS_CONFIG` the test uses an in-memory fixture. Each cycle admits
four 767-token requests, seals row 191, appends row 192 and verifies one
4 × 64 sparse read plus the two boundary rows per request. The indexed
sparse read must fetch 149,504 bytes in 512 native or 256 interleaved
intervals. The replay injects misses into the coordinator and exercises
the actual page source, transfer and worker calls. It excludes the model,
top-k kernel, scheduler mapping, P/D and attention.

Compare both layouts with both switches off, then vary each switch
independently and together in forward and reverse order. JSON `samples`
excludes the single warmup cycle. Timings include synchronization at each
CUDA stage boundary. SDK, transfer, plan and native counters include warmup.
Compare prefill, seal submission and drain, append, swap, boundary read and
retirement separately. Track `c4_slot_fetch_batches` and `c4_slot_hits`
for writeback, and `write_base_read_bytes` for copy-on-write. This short
replay checks costs and correctness. It cannot establish model TPOT or p99.

## Batching a shared index group

A single layer already submits the missing pages of several requests via
`gather_scoped`. For a real `_prefetch_groups` entry, set
`HISPARSE_BATCH_SHARED_LAYERS=1` before startup to combine the anchor and
followers in the same read batch. The default is 0. The option requires
scoped staged reads (`HISPARSE_SCOPED_READS=1`, enabled for native READ by
default) without an extra host or staged page cache. The mapped-history
reader has its own submission path.

`_run_swap_in_kernel` exports one miss plan. The page source groups positions
once by request and page, validates destinations against every layer and
uses the original request-bound handle for each read. Each layer keeps
its own target tensor. The coordinator makes the group ready only after
all copies succeed. A recoverable failure invalidates the planned rows.
A failed DMA drain blocks slot reuse until the worker is restarted.

For a paired comparison use two or more requests and layers sharing an
index. Keep the plan and output bytes identical. With
`HISPARSE_PROFILE=1`, check `read_scoped_multi_target_chunks` and
`read_scoped_multi_targets`, then count actual SDK calls, native posts and
completion waits. Window splits and mutable tails can still separate
batches. Report decode p50 and p99 with the group enabled and disabled.
Single-layer Lab playback cannot establish multi-layer coverage.
`TestHostOnload.test_two_requests_and_shared_layers_use_one_read` checks
the two-request, two-layer case with an in-memory Worker endpoint.

## Tests

From the SGLang root with CPU PyTorch and the matching shared package
installed, run the coordinator and page-source tests.

```bash
PYTHONPATH="$PWD/python:$ONLOAD${PYTHONPATH:+:$PYTHONPATH}" \
  python test/manual/mem_cache/test_hisparse_datasystem_cpu.py
```

The Lab driver `scripts/native_read.py --framework sglang` calls the same
page source directly with fixed top-k inputs. Check SDK/Worker counters and
device bytes separately in a two-Worker run. This component replay does not
exercise a full engine, attention, prefix publication or CUDA Graph capture.

## P/D request snapshots

The DataSystem connector uses the existing SGLang disaggregation callbacks.
Use the same HiSparse `datasystem` settings, namespace, model revision and
layout on P and D. In addition to the connection settings, set

```json
{
  "compatibility_id": "immutable-model-and-layout-revision",
  "pd_handoff_secret_env": "SGLANG_PD_HANDOFF_KEY",
  "pd_handoff_mode": "adopt",
  "pd_handoff_timeout": 120
}
```

Provide the same 32-byte hexadecimal secret through the named environment
variable on both sides. Never commit the secret, ticket, or configuration
file. Each attempt needs a fresh bootstrap room. A different prompt, room,
layout, or mode produces a different ticket. Omitting the mode retains the
original `copy` protocol. An SDK without request handoff support cannot run
`adopt`. Use single-rank CUDA DSA with unpooled index keys, no draft tokens,
CUDA Graph disabled and a supported NIXL or Mooncake P/D bootstrap. The
request snapshot does not replace bootstrap, sampling metadata or transport
completion. The native sender only accepts page-aligned prefixes. An aligned
prompt needs no native KV destination rows, while a partial last page still
uses up to one native page. The registered host ingress pool remains required.

| Stage | Callback | State and completion |
|---|---|---|
| P, last send | `publish_pd_snapshot` | Write main KV and indexer roles, including private full pages and the tail. `publish_request` seals the sources and publishes the root last. |
| D, preallocation | `prepare_pd_receive` | Allocate D-local token indices. Reserve only the aligned native suffix. |
| D, after native completion | `accept_pd_snapshot` | `claim_request` reads the ordered request index. Validate length, role coverage and layout. `adopt` holds the named objects as a group. Restore the indexer in batches and bind `pages[layer,page]` to the adopted transfer and original ObjectRef. |
| P, after ACK | `poll_pd_snapshot` | `finish_request` retires the offer and drops P's holds. The destination owns cleanup of transferred private data. |
| D, decode | `admit_request_direct` and `_apply_plan` | Install logical host rows. Short sequences preload before use. A miss resolves through the local page table and existing native READ path. Physical bindings may still be cold. The worker proxy always needs its local submission RPC. |
| D, append | `_eager_backup_previous_token` | Fork the imported partial page once with `base_store`. Later writes target D's own scope. Eligible D-owned complete pages may seal asynchronously. |
| D, release | `release_request` | Drain pending seals and cached accesses before closing the adopted reader, then release D-local objects. |

The root contains `length`, ordered `public` prefix keys and `sglang_dsa`
with schema version, compatibility ID, page size, row width, expected roles,
private boundary and final valid-row count. The SDK index maps
`{logical_page}/kv{layer}` and `{logical_page}/index{layer}` to references
and their source scopes. A partial page is visible only through the committed
length. Per-step lookups never need the request root again. Subsequent
checkpoints and takeover of a crashed decoder are outside this protocol.

A single claimant wins the claim/cancel race. A lost ACK retries the same
decision, including when the original request was cancelled. No slot becomes
visible before confirmation. A displaced slot rejects completion and the
detached receipt remains queued for cleanup. An ambiguous DMA completion
quarantines the worker. A timeout cannot revoke a claim in use.

### Physical grants and tail ownership

In `pd_handoff_mode="adopt"`, P writes a compact ordered request index
(`request_index_format="compact"`, or `"json"` for comparison). It carries
logical roles and immutable references. D establishes its own physical read
permissions under its own native session. Keep `native_commit_bind=false`
on P and set these keys in D's store configuration.

| Option | D behavior |
|---|---|
| `native_read_prebind="lazy"` | Default. Grant on first use. |
| `native_read_prebind="prefetch"` | Prepare recent pages up to a positive `native_read_prebind_bytes` budget. The SDK charges the full size of each unique object without copying its payload to D. |
| `native_read_prebind="all"` | Prepare every inherited main KV page. A positive byte limit must fit the set. Failure aborts the claim before publishing the slot. |
| `native_commit_bind=true` | Trusted client mode only. Return a grant with each private commit when supported. A declined grant still requires first-read binding. |

`_install_pages` validates the logical D token indices, source roles and
sizes, restores the indexer, then asks the adoption to
`prepare_native_reads` for `{page}/kv{layer}` newest page first, across
layers. Indexer objects are excluded. `_confirm` installs the local
`requests[slot]` only after ACK. An uncertain ACK retains the receipt and
its grants, including during cancellation. `RequestPages.close` drains seals
and releases the adoption and D's private grants before worker shutdown.

For a miss, `DataSystemPageSource.gather` computes `divmod(source, page_size)`
and selects `pages[layer, page]`. A bound client READ issues directly to B,
while a Worker READ retains a local RPC. With `HISPARSE_PRIVATE_TAIL_BYTES`
and `HISPARSE_ASYNC_SEAL_DEPTH` configured, D can serve appended rows locally
until a sealed page becomes visible. The gather validates unique destination
slots before permitting the shared adapter to group remote reads separated
by a private tail. Compare `HISPARSE_MERGE_TAILS=0` and `1` with
`HISPARSE_SCOPED_READS=1`.

### Verification

Run the coordinator tests against a DataSystem checkout without installing
the C++ extension. The in-memory endpoint replaces the native transport.
The 128-step backup test checks the first skipped token, private CoW, async
seal and cleanup. A separate test checks both native modes for 128 plans,
including four selected 3-byte rows per batch without ordinary Get calls.

```bash
PYTHONPATH="$PWD/python:$ONLOAD${PYTHONPATH:+:$PYTHONPATH}" \
HS_NATIVE_SDK="$DS_B089" \
  python test/manual/mem_cache/test_hisparse_datasystem_cpu.py -k test_pd_adopt
```

For two real clients on the field cluster, use the installed B089 SDK
matching the Workers. Set `HISPARSE_DS_CONFIG` to a local JSON file containing
only the shared adapter store settings. Use a dedicated test namespace.
Run once per `native_read_mode` with the same endpoints and capture the
printed before/after counters. The script creates a unique namespace and
uses private objects. Its tensors are on CPU. Real CUDA attention, process
isolation, bootstrap and the zero-length last native send need a separate
two-engine run. Do not infer link or GPU performance from this test.

```bash
PYTHONPATH="$PWD/python:$ONLOAD${PYTHONPATH:+:$PYTHONPATH}" \
HISPARSE_DS_CONFIG="$FIELD_CONFIG" \
  python test/manual/mem_cache/test_hisparse_datasystem_cpu.py -k test_pd_adopt_live_workers
```

The cold-page test also runs with the in-memory endpoint if the config
is absent. On the field cluster use B089 only. Compare lazy, budgeted and
full binding with identical endpoints. Set `HISPARSE_READ_POLICY=exact`,
`HISPARSE_PRIVATE_TAIL_BYTES=1048576` and `HISPARSE_ASYNC_SEAL_DEPTH=2`.
It imports 128 private KV pages of 64 rows × 584 bytes. Each step `i` reads a
distinct historical page `(37*i) % 128`, a newly appended row and, after
step zero, the first row again. Steps 64 and 128 drain the seal before
reading the new row. Compare `admitted`, `decoded` and `released` counters.
Full prebind plus trusted commit binding must install both grants with
zero additional native READ or BIND RPCs during decode. Publication and
release RPCs remain. This isolated test requires zero grant sets at release.
It deliberately drains and verifies tensors, so measure latency separately.

### Request-private extents

In the HiSparse `datasystem` configuration set `pd_handoff_mode="adopt"`,
`request_index_format="compact"`, `rh2d_mode="staged"` and
`extent_pages=16` on both sides. The default `extent_pages=1` preserves
the existing page publisher. Extent mode first reuses any continuous,
verified public prefix. Starting at the first absent or mismatched page,
P stores new history privately. A request that skips prefix insertion can
use private extents for its full aligned history. Public pages keep their
own object identities and may outlive P and D.

| Call | Input and processing | Result |
|---|---|---|
| `DataSystemPDHandoff.publish` | Translate logical token rows to P's physical KV rows and choose the extent policy for this offer. | One private scope per request. The policy does not change ordinary prefill or decode. |
| `DataSystemPageSource.append` | Group full private pages by layer. Each `RequestPages.write_extent` supplies a list of page-relative destination rows to a single `PageTransfer.write_extent`. | `state.pages[layer,q]` stores the transfer and the slice. The table and length change only after every layer succeeds. |
| `_private_pages` | Group full indexer pages by layer, using indexer-specific value and scale offsets. | The offer contains roles `q/kvL` and `q/indexL`. The private suffix can mix parent-backed pages with a single final partial page. |
| `_install_pages` | Validate the claimed role set and sizes, restore indexers and prepare the distinct inherited KV parents. | D installs its local page table after ACK. It uses its own token and device slots. |
| `_apply_plan` | Resolve each missing row in the local table. The SDK adds the slice offset to the row interval in the parent. | Precise READ from the parent. Client mode can submit directly with a valid grant. Worker mode keeps the A Worker call. |

The compact writer emits HSP4 for a request containing private slices.
Only the immutable parent retains a content digest. The SDK maps each
role to a bounded range and checks the parent and stride. D installs
references in a pending state, restores the indexer and publishes this
state only after ACK. The public prefix still requires content validation.
Use `request_index_format="hsp3"` on a new P when D still needs page
digests. Upgrade readers first and drain HSP4 tickets before rollback.

In the live test, compare `prefill_sdk`, `publish_pd_snapshot_ns` and
`accept_pd_snapshot_ns` with the same logical pages, physical parents and
READ policy. Confirm the encoding with the SDK counters. Only a run
containing a multi-page private extent exercises the slice format.

An extent contains at most `min(extent_pages, floor(window_bytes / page_bytes), floor(64 MiB / page_bytes))`
pages of the same layout. A one-page remainder uses ordinary page commits.
The first D append to a partial page forks the existing tail. The request's
read grants cover inherited parents through the last DMA completion. A
failed indexer write aborts publication, and an uncertain DMA drain keeps
the state quarantined.

Run `test_pd_adopt_live_workers_cold_and_seal` with
`HISPARSE_PD_COLD_KIND=page` for 128 distinct logical pages, or
`HISPARSE_PD_COLD_KIND=parent` for 128 distinct physical KV objects.
The latter uses `128 * extent_pages` pages, with a write window of at least
`37376 * extent_pages` bytes. The test accepts 1 to 128 pages per extent.
At 128 the parent sweep uses 584 MiB of main KV plus indexer data and
working storage. Compare `logical_pages`, `history_objects`, grants,
readbacks at both seal boundaries and cleanup. Use the page sweep for
equal-size comparisons. The parent sweep deliberately grows the input.

## Confirmed private writes

The adapter writes prefill KV and indexer extents into the SDK write
window and waits for `write_blocks` before committing. With a capable
standard volatile writer, `HISPARSE_CONFIRM_CREATED=1` suppresses payload
readback for confirmed new objects. Duplicate and unknown creation
results retain confirmation. Existing public manifests still require
content digests. The coordinator keeps the previous page table until
all layers of a write have completed.

Compare the same 128-step workload with `HISPARSE_CONFIRM_CREATED`,
`HISPARSE_SEAL_BORROW` and `HISPARSE_DECODE_IDENTITY` set to zero, then
enable each switch in order. The last mode requires an upgraded native
READ stack, private asynchronous tails and
`HISPARSE_PRIVATE_DATA_RECEIPT=0`. A digest-free terminal page stays
private to D and cannot enter a published snapshot. Drain requests
before reverting the SDK or Worker.

Check `prefill_sdk.write_data_created_bytes` against
`prefill_sdk.write_confirm_bytes`. The two completed tails contain
74,752 bytes. With borrowing and identity enabled,
`decode_transfer.seal_borrowed_bytes` should equal this value and
`sdk.write_decode_identity_keys` should be two. Verify immediate reads at
steps 64 and 128, all indexer page positions and final grant release.

When a request closes, `DeferredSeals.drain_store` waits for every
pending layer written to its private store. Other requests retain their
own page tables and access rights. Worker teardown, observed seal
failures and older adapters still drain the complete queue. Compare
`HISPARSE_ASYNC_SEAL_WORKERS=1` and `2` at fixed depth. A single worker
can still delay independent commits that have not started. Include
backpressure, per-request release and final teardown in latency results.
