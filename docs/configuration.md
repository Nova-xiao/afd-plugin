# AFD configuration

Pass settings through vLLM `--additional-config` under the `afd` key. Omit
`afd` to disable the plugin. When `--worker-cls` is omitted, AFD selects the
Attention or FFN worker for CUDA or standard Ascend NPU. Explicit worker paths
are accepted for compatibility, but are not stable launch interfaces.

Both roles require `VLLM_USE_V2_MODEL_RUNNER=1`. Attention uses native
ModelRunnerV2; FFN is connector-driven. Send requests only to the Attention API.

## Common fields

```json
{
  "afd": {
    "role": "attention",
    "connector": "P2pNcclAFDConnector",
    "async_dp": false,
    "host": "127.0.0.1",
    "port": 1239,
    "afd_process_group_timeout_s": 120,
    "num_attention_ranks": 2,
    "num_ffn_ranks": 1,
    "compute_gate_on_attention": false,
    "connector_extra_config": {}
  }
}
```

| Field | Default | Meaning and constraint |
| --- | --- | --- |
| `role` | `attention` | `attention` or `ffn`. |
| `connector` | `P2pNcclAFDConnector` | One of the five connectors linked below. |
| `async_dp` | `false` | Must be `true` for CAM async and CAM async Mega, and `false` for synchronous connectors. |
| `host` | `127.0.0.1` | Shared, reachable rendezvous host; placement depends on the connector. |
| `port` | `1239` | Rendezvous port in `1..65535`, separate from the HTTP service ports. |
| `afd_process_group_timeout_s` | `120` | Positive rendezvous timeout in seconds; also bounds the NPU native DBO startup barrier, not device-kernel execution. |
| `num_attention_ranks` | `1` | Positive total Attention worker count, including DP/TP ranks. |
| `num_ffn_ranks` | `1` | Positive total FFN worker count, including DP/TP ranks. |
| `compute_gate_on_attention` | `false` | Gate placement; allowed values depend on the connector and model. |
| `connector_extra_config` | `{}` | Connector-specific mapping; unknown keys fail in the selected connector parser. |

The example describes Attention in a 2A1F deployment. Set `role` to `ffn` on
FFN; all ranks must agree on rendezvous and topology. Role rank is derived at
runtime and is not a configuration field. Increase the rendezvous timeout when
model loading or rank placement delays group initialization.

## Compatibility aliases

`afd_connector`, `afd_role`, `afd_host`, `afd_port`, and `async` map to
`connector`, `role`, `host`, `port`, and `async_dp`. Supplying an alias and its
canonical key together is rejected. Unknown top-level AFD keys are rejected;
put connector-specific settings under `connector_extra_config`.

## Connector-specific settings

Each guide owns its extra fields, topology rules and launch examples:

- [NCCL P2P](gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md#configuration): synchronous CUDA;
  extra config must be empty.
- [DeepEP M2N](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#configuration): synchronous CUDA;
  Attention-side routing and FFN TP1.
- [CAMP2P](npu/CAM_P2P_CONNECTOR_USER_GUIDE.md#afd-configuration): synchronous NPU;
  `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1
  (omit the legacy connector-local `compute_gate_on_attention` key).
- [CAM async](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#afd-configuration): NPU;
  requires `async_dp=true`, `compute_gate_on_attention=true`, and `dynamicQuant=1`.
- [CAM async Mega (A5)](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#configuration-contract): experimental
  Ascend A5; requires `async_dp=true`, `compute_gate_on_attention=true`, and
  `enable_fused_mc2=0` with optional `attn_ranks_per_dp`.

For Async Mega load experiments, set Ascend's top-level `enable_force_eplb`
to `true` on Attention. This replaces the model's expert IDs and invalidates
accuracy measurements. See the [routing details](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#configuration-contract).

See [supported configurations](support.md) before combining graph, DBO,
parallelism, or quantization settings.

## Environment variables

This section is the single reference for AFD-owned and AFD-required environment
variables. Connector guides and build READMEs link here instead of repeating
defaults.

### Runtime and execution

| Variable | Default | Scope | Meaning and constraint |
| --- | --- | --- | --- |
| `VLLM_USE_V2_MODEL_RUNNER` | unset | Both | Must be `1` on both Attention and FFN roles; ModelRunnerV2 is required. |
| `VLLM_PLUGINS` | auto-discovery | Both | Optional comma-separated allow-list (for example `afd` on CUDA, or `ascend,afd` on Ascend) when restricting loaded vLLM plugins. |
| `AFD_FORCE_SPAWN_MULTIPROCESSING` | unset | NPU | Set to `1` to force `multiprocessing` `spawn` start method on package import for affected CAM async recipes. |
| `BATCH_SIZE_FACTOR` | `1` | NPU | Decimal in `(0, 1]` scaling native Async CAM receive capacity (`floor(262144 * BATCH_SIZE_FACTOR)` rows); must allocate at least one row and cover Push dispatch envelopes. |
| `AFD_CUST_OPAPI_LIB_PATH` | auto-detected / `libopapi.so` | NPU | Path to the packaged AFD custom ACLNN `libcust_opapi.so` (or A5 `libafd_cust_opapi.so`) library; populated automatically by the AFD loader when installed. |
| `NVSHMEM_HOME` | unset | CUDA | Explicit NVSHMEM root (`include/` and `lib/`) used at build time and runtime by the opt-in `_C_gpu_async` extension when not loading from the `nvidia.nvshmem` wheel. |

### Diagnostics and routing simulation

| Variable | Default | Scope | Meaning and constraint |
| --- | --- | --- | --- |
| `AFD_ASYNC_MOE_LAYOUT_LOG` | `0` | NPU | Boolean (`1`/`true`/`yes`/`on`). Logs shape-only parent token extent, CAM-local slice, padding, and TP gather state on Attention without device sync. |
| `AFD_CAM_OP_IO_LOG` | `0` | NPU | Boolean (`1`/`true`/`yes`/`on`). Logs tensor shape, dtype, and device around Async CAM operator calls without reading device values; disable for performance runs. |
| `AFD_FORCE_BALANCED_TOPK_IDS` | `0` | Both | Boolean (`1`/`true`/`yes`/`on`). Diagnostic balanced top-k routing override; disable for accuracy and performance runs. |
| `VLLM_MOE_ROUTING_SIMULATION_STRATEGY` | unset | CUDA | Set to `afd_balanced` to select AFD's deterministic balanced routing simulator registered via vLLM's `RoutingSimulator` interface. |
| `AFD_BENCHMARK_FORCE_LB_TOPN_PER_RANK` | `0` | CUDA | Optional non-negative integer limiting each rank's active expert pool when `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=afd_balanced` (`0` uses all local experts). |

### Profiling

AFD runners expose plugin-owned profiler controls under four role/backend
prefixes:

- CUDA: `AFD_GPU_ATTENTION_PROFILER_*` and `AFD_GPU_FFN_PROFILER_*`
- Ascend NPU: `AFD_NPU_ATTENTION_PROFILER_*` and `AFD_NPU_FFN_PROFILER_*`

| Suffix | CUDA default | NPU default | Meaning |
| --- | --- | --- | --- |
| `_ENABLE` | `false` | `false` | Boolean (`1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`) enabling the role profiler. |
| `_WAIT` | `2500` | `2` | Schedule `wait` steps before warmup. |
| `_WARMUP` | `1` | `1` | Schedule `warmup` steps. |
| `_ACTIVE` | `10` | `10` (Attention), `20` (FFN) | Schedule `active` traced steps. |
| `_REPEAT` | `1` | `1` | Number of profiler schedule cycles. |
| `_SKIP_FIRST` | `0` | `1500` | Initial steps skipped before the first `wait`. |
| `_DIR` | `./profiler_logs/{attn,ffn}` | `/tmp/profile/{attn,ffn}` | Trace output directory; falls back to `VLLM_TORCH_PROFILER_DIR` when unset. |
| `_WITH_STACK` | — | `false` | NPU-only boolean enabling Python stack and module capture. |

### Native build controls

| Variable | Default | Scope | Meaning |
| --- | --- | --- | --- |
| `AFD_BUILD_ASCEND_OPS` | auto-detect | NPU | Force (`1`) or skip (`0`) building the Ascend custom ops and `_C_ascend` extension during install. |
| `AFD_SKIP_ACLNN_BUILD` | `0` | NPU | Set to `1` to skip rebuilding the ACLNN operator run package while compiling `_C_ascend`. |
| `SOC_VERSION` | `910c` | NPU | Target Ascend SoC for native builds (`910c` / `ascend910_93*` for A3; `ascend950` for A5). See [native Ascend builds](../csrc/npu/README.md). |
| `AFD_BUILD_GPU_ASYNC_OPS` | `0` | CUDA | Opt-in (`1`) build of the NVSHMEM `_C_gpu_async` extension. See [async GPU extension](../csrc/gpu/README.md). |
| `AFD_CUDA_ARCHITECTURES` | `90` | CUDA | Semicolon-separated CMake `CUDA_ARCHITECTURES` list when `AFD_BUILD_GPU_ASYNC_OPS=1`. |
| `MAX_JOBS` | CPU count | Both | Parallel build jobs passed to CMake when building native extensions. |

## VA035 offline Flash experiment

The [VA035 launcher](../recipe/npu/va035/README.md) sets
`AFD_VA035_OFFLINE=1` to isolate the process from the general 0.34 patches
and assigns a separate loopback `AFD_UNION_PORT`. Its worker selects
`DSV41AsyncMegaAFDConnector` with the in-tree DeepGEMM kernels, async DP and
gate-on-Attention. Set `AFD_MAX_MBT` at build time. Each slot holds half this
maximum rounded up to a power of two (4096 through 65536 rows). All eight
sources share a fixed FFN layout. Each run resolves `AFD_DG_ROOT` and
`DG_JIT_CACHE_DIR` from the latest successful build. Recalibrate after changing
the build, runtime MBT or DP load. Changing only the merge limit reuses the
same KV calibration.
Use `CONTAINER` and `MODEL_PATH` for host paths. `AFD_RUN_ROOT` defaults
to the sibling directory `afd_va035_runs`. `AFD_INITIAL_GIB` and
`AFD_MARGIN_GIB` each default to 4 per card. `AFD_STEPS` defaults to 120
full batches per A. Recalibrate after changing these settings. `MAX_JOBS`
controls the binding build. `AFD_RUN` and `AFD_KV_BYTES` are generated
internally. This connector is private to the offline worker.

The offline benchmark accepts these host environment variables. The launcher
passes them into the container. AFD smoke and accuracy use fixed inputs at MBT 8192
and honor the runtime merge limit. Smoke also exercises both outstanding slots.
Use `full` to keep the model resident for smoke, real-router accuracy and
balanced calibration. Each DP needs a scheduled budget of at least 8192
tokens for this mode. Run `benchmark` separately with the same settings.

| Variable | Default | Meaning |
| --- | --- | --- |
| `AFD_MAX_MBT` | 8192 | Build only. Maximum tokens per AFD Attention DP, up to 131072. Use at least 8192 for smoke and accuracy |
| `AFD_DG_LAYER_TIMING` | 0 | Set to `1` for steady-state NPU events in both benchmark modes. See [layer timing and Native URMA](../recipe/npu/va035/README.md#前后-20-层耗时与-native-urma-基线). |
| `NATIVE_DG_COMBINE_TRANSPORT` | mte | Native EP8 only. `mte` keeps image DG. `urma` requires the rebuilt extension and UBC_CTP links for remote Combine rows. |
| `AFD_DG_FFN_PROFILE` | 0 | Use `1` for F pipeline counters or `2` for code sections and per-group Combine timing. Rebuild once and recalibrate after switching. See [sampling and interpretation](../csrc/npu/deep_gemm/SWEEP.md#ffn-流水打点). |
| `AFD_DG_DISPATCH_ROWS_PER_STEP` | 2 | Maximum routed rows each AIV1 pulls per split FFN scheduler turn (1–8). Use the same value on all ranks and recalibrate after changes. |
| `AFD_DG_COMBINE_INFLIGHT_GROUPS` | 1 | Maximum outstanding groups of 16 output blocks per split DG URMA Combine queue (1–3). MTE accepts 1 only. Use the same value on all ranks and recalibrate after changing it. See [VA035 experiments](../recipe/npu/va035/README.md#调整-urma-combine-在途组数). |
| `AFD_DG_COMBINE_ROWS_PER_STEP` | 2 | Independent row limit for each AIV1 writing results (1–8). Both limits apply to MTE and URMA. See [VA035 experiments](../recipe/npu/va035/README.md#调整-ffn-每轮通信行数). |
| `AFD_DG_COMBINE_COMPRESS` | 0 | Experimental split DG only. Set to 1 on all ranks for reversible BF16 Combine encoding on MTE or URMA. Slots below 4,096 tokens stay raw. Rebuild once and recalibrate after switching. See the [VA035 comparison](../recipe/npu/va035/README.md#combine-无损压缩). |
| `AFD_DG_EARLY_REDUCE` | 0 | Split DG only. Set to 1 to reduce ready tokens on AIV0 during shared expert computation. Supports MTE and URMA. All ranks must agree. Recalibrate after switching. See the [VA035 comparison](../recipe/npu/va035/README.md#a-侧提前规约). |
| `AFD_DG_SEND_BUCKET` | 0 | Split DG only. Set to 1 to bucket A.Send routes by expert for slots with at least 5120 tokens. Independent of both transports and Dispatch deduplication. All ranks must agree. Recalibrate after switching. See the [VA035 comparison](../recipe/npu/va035/README.md#a-侧路由分桶). |
| `AFD_DG_DISPATCH_DEDUP` | 0 | Split DG only. Set to 1 to read a token's FP8 input and scales once per destination F and reuse them for its local experts. Applies to MTE and URMA. All ranks must agree. Recalibrate after switching. See the [VA035 comparison](../recipe/npu/va035/README.md#dispatch-输入去重). |
| `AFD_DG_DISPATCH_TRANSPORT` | mte | One transport for all DG FFN activation and scale reads on both links. Choose `mte` (UB_MEM) or `urma` (UBC_CTP). Independent of Combine. Use the same setting on all ranks and recalibrate after switching. |
| `AFD_DG_DISPATCH_MESH_AIVS` | auto | Split DG only. `auto` keeps the original mapping. For explicit N (0–32), MTE splits N single-path AIV1s across the two domains, with the remainder on multi-path. MTE writes follow those aliases. URMA assigns the first N readers to Mesh (`auto` uses zero). |
| `AFD_DG_DISPATCH_P1_AIVS` | 0 | Split DG only. Assign the next N URMA readers to P1 and the rest to P2. Mesh + P1 must not exceed 32 per F. |
| `AFD_DG_COMBINE_MESH_AIVS` | 0 | Split DG only. Assign the first N URMA writers to Mesh, independently of the read split. |
| `AFD_DG_COMBINE_P1_AIVS` | 0 | Split DG only. Spread N P1 writers across the non-Mesh cores and use P2 for the rest. Mesh + P1 must not exceed 32 per F. Positive write counts require URMA Combine. See the [A5 experiment](../recipe/npu/va035/README.md#urma-三路分流与-mte-双路配置). |
| `AFD_DG_ROOTINFO` | /etc/hccl_rootinfo.json | Device inventory for explicit URMA switch planes and physical port checks. Paired MTE uses the layer-1 UB_MEM endpoints directly. |
| `AFD_DG_PORT_CHECK` | 0 | Set to 1 for per-F UB business FLIT snapshots in the split DG sweep or VA035 recipe. See [port checks](../csrc/npu/deep_gemm/SWEEP.md#物理端口验证). |
| `AFD_DG_IPC_TRACE` | 0 | Set to 1 in `sweep_bs.sh` for split MTE [IPC diagnostics](../csrc/npu/deep_gemm/SWEEP.md#ipc-映射诊断). The communication benchmark uses `--trace-ipc`. |
| `AFD_DG_PORT_DEVICES` | unset | Optional eight comma-separated physical IDs in union rank order to override ACL device resolution for counter collection. |
| `AFD_DG_HCCN_TOOL` | hccn_tool | Counter reader executable available inside the test environment. |
| `AFD_DG_COMBINE_TRANSPORT` | mte | DG FFN return path. `mte` uses mapped UBMEM stores. `urma` requires UBC_CTP links and uses HCOMM queues. Set the same value on all ranks. Recalibrate after switching. |
| `AFD_DG_SOURCE_ORDER` | contiguous | FFN input reads within each expert. `contiguous` follows the merged source list. `interleaved` uses the Native DG coprime stride across nonempty attention ranks. Set the same value on all ranks before startup. |
| `AFD_DG_MERGE_LIMIT` | 4 | Runtime limit on ready same-layer tickets per FFN launch. Any integer from 1 through 8, with 1 for individual claims |
| `AFD_MBT` | 8192 | Runtime tokens per AFD Attention DP before the two-way split, bounded by the compiled maximum |
| `NATIVE_MBT` | 4096 | Token capacity per native DP |
| `INPUT_LEN` | 4096 | Tokens per request on every DP |
| `DP_INPUT_LENS` | Unset | Comma-separated prompt lengths in DP rank order, overriding `INPUT_LEN` |
| `DP_BATCH_SIZES` | Unset | Comma-separated requests per real forward in DP rank order. Defaults to `floor(MBT / longest prompt)` on every rank |

Use four entries for AFD or eight for native. Each length must be a positive
multiple of 128 below 16384 for complete forced-routing cycles and context space
for one output token. Each request count must be positive and its product with
the local input length must fit MBT. The scheduler issues that product per rank.
All ranks reserve twice the largest request count for two in-flight batches.
See the [experiment examples](../recipe/npu/va035/README.md#调整-mbt-和-dp-负载).
