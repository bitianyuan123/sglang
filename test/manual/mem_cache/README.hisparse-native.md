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
