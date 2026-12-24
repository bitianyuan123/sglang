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
