# NPU operator benchmarks

Standalone performance harnesses for Ascend NPU operators under `tests/npu/`.
See [NPU validation](README.md) for environment setup, runtime contract checks,
and numerical precision suites.

## A5 communication bandwidth

Run the [AIV and CCU sweep](../../csrc/npu/deep_gemm/SWEEP.md#aiv-与-ccu-纯通信带宽)
from the repository root on a single eight-device 950DT host. Keep devices
0–7 in their original order. Reserve the domain and monitor it with the guard.

- `--suite dg` runs the bundled DG MTE and URMA loops and a custom CCU kernel
  over the same routed rows. F4 through F7 independently pull from A0 or
  write back to A0. Each direction runs with one to four active F devices.
- `--suite collective` (default) measures contiguous sparse HCCL AlltoAllV
  traffic using AIV or CCU scheduling. Both suites verify received bytes and
  report payload rates alongside sampled UB traffic.

```bash
source csrc/npu/deep_gemm/env.sh
python3 -m tests.npu.mega_device_guard \
  --devices 0,1,2,3,4,5,6,7 --reserve 0,1,2,3,4,5,6,7 \
  --reservation "$RESERVATION" --output build/comm-guard \
  -- python3 -m tests.npu.mega_comm_bandwidth --suite dg --output build/comm-run
```

Set `RESERVATION` to the agreed window ID and choose fresh output directories.
Keep the guard report with the results. Discard measurements when the guard
detects overlapping jobs or loses telemetry.

### Mixed Mesh and switched reads with concurrent URMA writes

Use the same guard and environment. Replace the command after `--` with

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid --dispatch-transport urma \
  --mesh-aivs 0 8 16 24 32 --active-f 1 2 3 4 --profile off \
  --output build/comm-hybrid
```

- `--dispatch-transport urma` (default for this test) uses URMA for all
  readers. Repeat with `--dispatch-transport mte` in a fresh output directory
  for all-MTE reads. URMA assigns the first N AIV1s to Mesh, the next
  `--dispatch-p1-aivs` cores to P1 (default zero), and the rest to P2. MTE distributes the N single-path cores across two 16-core
  domains, with the extra core in the first domain for odd N. The
  remaining cores use multi-path. MTE requests both mappings in one
  acquire and leaves physical port selection to the device.
- Run `hybrid` alone. The default matrix includes Dispatch alone, one URMA
  Combine control per peer group and `duplex` for every split. Select
  individual cases with `--directions dispatch` or `--directions duplex`.
  In duplex, all 32 readers also progress writes within the same kernel,
  with prefilled BF16 output. The run excludes GEMM and activation.
- Read `hybrid.csv` for matching controls and joint completion times.
  Both duplex rates use the same elapsed time, including the slower tail.
  Compare `duplex_us` at the same fanout against both pure-read mappings.
  The two rows for a duplex case in `summary.csv` share one event window.
  See [measurement details](../../csrc/npu/deep_gemm/SWEEP.md#mesh-与交换网络混合-dispatch).
- For paired MTE reads **and** writes, set both transports to `mte`.
  Each core writes through the same alias it used for reads. The report
  pairs both isolated controls with the same split in duplex mode.

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid \
  --dispatch-transport mte --combine-transport mte --active-f 1 4 \
  --mesh-aivs 0 8 16 24 32 --check-ports --profile off \
  --output build/comm-paired-mte
```

`--check-ports` reads per-F business FLIT counters with `hccn_tool` outside
the timed rounds. Each case in `port_flits.csv` reports Mesh, P1 and P2
deltas. `report.zip` contains per-port shares in `port_flits_by_port.csv`
and raw snapshots under `flits/`. For equal-row
isolated reads check F RX, for writes check F TX. The test checks the
Mesh share for MTE and each of the three shares for URMA. It flags deviations
above five percentage points from N/32, missing traffic on an assigned
path and unavailable counters. Duplex shares are observational. See the
[physical port checks](../../csrc/npu/deep_gemm/SWEEP.md#物理端口验证)
for device mapping and permissions. Use `--profile only` in a separate
run for msprof time series in `ports.csv`.

Add `--trace-ipc` to the MTE example above to capture the loaded libraries,
driver version, HCCL channel modes and Runtime IPC calls during window
registration. Compare `*/ipc/mappings.csv` in `report.zip` with the per-F
port counters. See [IPC diagnostics](../../csrc/npu/deep_gemm/SWEEP.md#ipc-映射诊断)
for the equivalent split-operator run and status definitions.

### Three-way URMA Dispatch and Combine

Use the same guard. Each F uses the same 32 AIV1s for both directions.
Choose the Mesh and P1 counts independently per direction. The sum must
be at most 32. All remaining cores use P2. This example reads with 12/6/14
and writes with 11/5/16 cores in Mesh/P1/P2 order.

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid \
  --dispatch-transport urma --combine-transport urma --active-f 1 2 3 4 \
  --dispatch-mesh-aivs 12 --dispatch-p1-aivs 6 \
  --combine-mesh-aivs 11 --combine-p1-aivs 5 --profile off --check-ports \
  --output build/comm-urma-three
```

The default matrix runs isolated reads, isolated writes and duplex cases.
For `--directions dispatch` omit the write options. For `--directions combine`
omit the read options. The test adds a P2-only write control. Use
`--plan-only` to inspect the matrix without a device. See the
[operator sweep](../../csrc/npu/deep_gemm/SWEEP.md#urma-三路分流与-mte-双路配置)
and [end-to-end recipe](../../recipe/npu/va035/README.md#urma-三路分流与-mte-双路配置)
for the equivalent environment variables.

### URMA Combine across two switch planes

Use the same guard. This sweep compares the six-port P2 control with
mixed writes and the two-port P1 control. It tests Combine alone and with
both all-Mesh and half-Mesh Dispatch at the same payload.

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid --dispatch-transport urma \
  --active-f 1 4 --mesh-aivs 32 16 --combine-p1-aivs 0 4 8 12 32 \
  --iterations 256 --rounds 3 --profile off --output build/comm-planes
```

- `--combine-p1-aivs N` assigns N of the 32 writers on each F to P1 and the
  remainder to P2. Eight writers on P1 match the 2:6 port ratio. The test
  adds the zero control automatically. Omit the flag for the original
  single-endpoint test. Use `--directions combine` without `--mesh-aivs`
  for writes alone.
- Keep device order 0–7. The test checks both ends of each switched CTP
  against `/etc/hccl_rootinfo.json` (override with `--rootinfo`). It matches
  both endpoint addresses independently of CTP enumeration order.
- In `report.zip`, read `combine_planes.csv` for the change in write
  bandwidth and time saved against P2 alone at the same F count and read
  split. For `duplex`, elapsed time includes both directions. Inspect
  `issues.txt` and the reservation report before using the comparison.

### MTE path modes and URMA on matching endpoints

Use this command after the guard's `--` to compare Dispatch reads and
Combine writes separately. Start with the six-port switch plane. The host
build needs CANN headers exposing `HcclChannelDesc.ubMemAttr.pathMode`.

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --paths p2 \
  --active-f 1 4 --rounds 3 --profile both --output build/comm-paths
```

- On each switch plane the test requests default, single-path and
  multipath MTE mappings, then runs URMA on the same endpoint pairs.
  Each mapping gets a fresh worker group. Use `--paths p2 p1 mesh` to
  include the two-port plane and a direct single-port control. Use
  `--active-f 1 2 3 4` for the full fanout sweep.
- The test matches both EIDs against `/etc/hccl_rootinfo.json` (override
  with `--rootinfo`). Each run records the selected links in `routes.csv`.
  Mesh uses a separate URMA channel bank for each active A0–F pair.
- In `report.zip`, compare the `plain` rows of `paths.csv` for payload
  rates and `multi_vs_default_bw_pct`. Use the corresponding `profile`
  rows to check the actual ports. `same_active_ports` requires matching
  port IDs on A0 and every active F for multipath MTE and URMA (single
  path on Mesh), with the expected counts. Missing samples yield
  `unverified`. Inspect `ports.csv` for the rates on each port and
  `issues.txt` for failed runs or limited overlap.

### Endpoint audit

Use the same guard with the following command after `--` to audit the
eight-rank endpoint selection. The probe builds an isolated DG host extension
and opens MTE, URMA and independent CCU channels without model weights.
Use a new output directory for each run.

```bash
python3 -m tests.npu.mega_comm_topology --output build/comm-topology
```

- Use `--static-only` for JSON inventory without NPUs. Override the input
  files with `--rootinfo` and `--topo`. These options only affect reporting.
- The default URMA Combine and `--urma dispatch` each open 32 channels.
  `--urma both` opens 64 on the same local endpoint. Use `--skip-ccu`
  without CCU development headers or set `--ccu-layer-index` as in the sweep.
- Read `summary.txt` and `routes.csv` in `report.zip` for the target EIDs and
  configured port groups on A0. Add `--ports-csv build/comm-run/ports.csv`
  for sampled A0 TX during Dispatch and RX during Combine. Confirm the
  mapping of msprof IDs to physical port names on the host. The bootstrap
  socket port in `queues.csv` serves channel setup only.
- An incomplete probe exits nonzero and retains partial output. The archive
  uses hashed EID labels and excludes the original machine files and logs.

## Async CAM communication benchmark

```bash
timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=4 \
  tests/npu/afd_async_performance.py --measure-mode both \
  --warmup 2 --iterations 10 --output .cache/async-cam-performance.json

timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=4 \
  tests/npu/afd_async_performance.py --measure-mode cycle \
  --warmup 5 --iterations 50 --dtype bf16 --dynamic-quant 1 \
  --output .cache/async-cam-cycle.json
```

An untimed precision round must pass before warmup. Warmup samples are excluded
from measured summaries. `both` runs separate `send` and `recv` schedules:

- `send`: receivers announce readiness before senders launch. Sender staggering
  and a receive guard are configured by `--sender-stagger-ms` and
  `--receiver-guard-ms`. Summaries include dispatch-send and combine-send.
- `recv`: senders announce readiness before native launch, then receivers wait
  `--receiver-delay-ms`. Only receive operators are synchronously timed;
  unmeasured sends are not synchronized before receivers can post.
- `cycle`: all four operators are measured without artificial delays. This is
  a serialized harness round with a synthetic expert transform.

Readiness describes a host about to launch, not a confirmed running kernel.
Delays apply only to the first call of each phase so later chunks drain freely.
Use a separate device-profiler run to establish whether peer waits or sender
overlap remain; this harness does not claim pure transfer or kernel latency.

| Metric | Boundary |
| --- | --- |
| `host_ms` | Native call through NPU synchronization, including launch and waits |
| `event_ms` | NPU stream events around the native call, including device waits |
| `lifecycle_ms` | Whole round including CPU metadata, transforms, control and delays |

CPU oracle work is excluded from measured rounds. Per-op intervals exclude the
expert transform and deliberate scheduling delay. Each dispatch-receive and
combine-send chunk is one sample; unequal chunk counts must not be treated as
equal request counts. JSON includes raw samples, per-rank mean/median/p95/min/max,
and the per-iteration maximum across ranks for complete-round latency. The p95
uses the nearest-rank definition. There is no inferred bandwidth or model
throughput claim.

Successful JSON reports are written after normal process-group teardown.

## Layered computation operator benchmark

`gmm_layered_performance.py` measures the two layered routed-expert operators on
the DeepSeek V4 Flash W4A8 / EP4 FFN path:

| Operator | Role |
| --- | --- |
| `gmm_swiglu_quant_v2_layered` | W13 grouped GEMM, SwiGLU, per-token quant |
| `grouped_matmul_layered` | W2 grouped GEMM, bfloat16 output |

Geometry is derived from the model rather than configured as an arbitrary grid:
`M = top-k * T / EP` from the per-rank source batch, and
`C = 262144 * BATCH_SIZE_FACTOR` from the host tiling. `C` appears in every
tensor shape and so participates in the tiling cache key; `M` reaches the kernel
only through `group_list` and does not. They are swept separately and reported
together with their ratio. `M/C == 1` exactly is unreachable, because `M` carries
a factor of three while `C` must be a power of two - but that does not cap
utilisation near the default sweep. Only `C` is constrained to a power of two, so
a source batch that is not one can land just under capacity: `--source-tokens
43690 --capacity 65536` gives `M = 65535` and `M/C = 0.99998`, still under the
uint16 bound. Each reported row states the utilisation it ran at.

```bash
# Plan only; no torch, no torch_npu, no device.
python3 tests/npu/gmm_layered_performance.py --dry-run

# Check the concatenated baseline, then measure and archive the report.
LOCAL_RANK=0 python3 tests/npu/gmm_layered_performance.py \
  --validate-baseline --report
```

It is a script, not a pytest module, so `AFD_RUN_ASCEND_OP_RUNTIME` does not
gate it and `SOC_VERSION=910c` belongs to the build rather than the run. The
only variable it reads is `LOCAL_RANK`, which selects the device and defaults
to 0. `--source-tokens` and `--capacity` are the run-time geometry inputs; no
environment variable feeds them.

`--only w13,w2,chain` selects the operators, `--distribution` chooses the routing
shape (`balanced` for steady-state load, `skewed` to introduce idle experts and
group-size spread), and `--layer-mode` chooses between repeating one layer and
rotating the whole list. Rotation is what a model forward does; its total is
reported divided by the layer count, so both modes are per-layer.

`--execution-mode eager,aclgraph` selects the launch paths and defaults to both,
because they answer different questions and only the pair separates them:

| Mode | What it measures |
| --- | --- |
| `eager` | Each operator call goes to the device as it is issued |
| `aclgraph` | One measured unit is captured into a reusable `NPUGraph`, then each sample replays it |

The report's execution-mode table puts the two side by side. Its speedup is the
graph's own contribution, distinct from the fusion contribution in the results
table, since both columns recompute the same weights on the same input with the
same layer selection. Both aggregation tables carry a Geometry column: a run may
sweep several `--source-tokens` or `--capacity` values that share every other
attribute, and keying without the geometry would let the last workload overwrite
the earlier ones. `aclgraph` warms up outside the capture and restores the
input before each start event, so neither one-time tiling nor the copy lands
inside a measured interval. Capturability is not assumed: the capture succeeding
on 910C is the evidence that neither binding nor either op_api entry reads a
tensor back to the host. What this harness does not do is compare the two paths
numerically - it times them - so graph-versus-eager agreement remains a precision
question.

Both paths reach the deployment as a walk over the layer list, so `rotate` is the
row that describes a real step. Eager issues one call per layer back to back, and
the deployment's captured graph is replayed once per layer, also back to back;
either way a step pays one timed unit's fixed cost per `L` layers, so a layer
costs `c + f / L`. The `single` pair instead charges a full `f` to every layer,
which is the cost of an isolated call rather than of a step, so it overstates the
gain. On 910C for `w13` the `rotate` pair reports about 1.03x.

How the graph is captured does not change that: one graph holding the whole list
replayed once and a one-layer graph replayed `L` times both cost `L * c + f`,
because only the first replay pays the pipeline fill and the rest hide behind it.
This harness captures the first form, the deployment uses the second.

What the graph removes is precisely the per-unit fixed cost: across the two
launch paths the decomposition table's `f` collapses while its per-call `c`
barely moves. Treat the graphed `f` as having fallen to the measurement floor
rather than as a precise ratio, since it is a difference of two nearly equal
numbers.

A results ratio below 1 does not mean the kernel is slower, and W2 is the case
that shows why. Under eager its steady-state figure is slightly under 1.00, but
the decomposition puts the two sides' per-call `c` within a fraction of a percent
of each other while the layered side carries the larger fixed term; nearly all of
the difference is that term over the layer count. Under a graph, W2 returns to
parity with its `c` still matching. Read a ratio as "is this configuration
faster", not "is this kernel faster".

W2 is compared against the fused built-in `npu_grouped_matmul`. W13 has no usable
fused counterpart, because that operator derives its output width from the
weight's own last dimension rather than unpacking packed int4, so its baseline is
the concatenation `npu_grouped_matmul` -> `npu_swiglu` -> `npu_dynamic_quant`.
`--validate-baseline` drives both that concatenation and the fused operator with
byte-identical tensors and checks that they agree before any timing run.

Both operators use the A8W4 MSD path, which may rewrite the activation buffer it
was handed. Each timed unit therefore gets a restored input, materialized and
synchronized before the start event so the copy never enters a measured interval.

Results print to the screen. `--report` additionally writes
`layered_computation_operator_benchmark.md`, which covers both operators in one
file.

It is a single-process script, not a `torchrun` one: it issues no collective, so
there is no rank layout to agree on. It loads the extension through the same
weaker check the other layered tests use, which requires the two compute
operators but not the four `afd_async_*` communication operators. `LOCAL_RANK`
selects the device and defaults to 0. It reads no `BATCH_SIZE_FACTOR` from the
environment - `--capacity` is the input and the factor is derived from it - so a
value exported for a CAM run does not perturb it.
