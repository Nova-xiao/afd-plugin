# CAM Async Mega Connector User Guide (Ascend A5)

`CAMAsyncMegaAFDConnector` is an experimental asynchronous Ascend A5 connector
for DeepSeek-V4-Flash and DeepSeek-V4.1-Flash (MXFP4 routed experts). It separates Attention dispatch
and combine from a fused FFN operator that receives, computes routed experts,
and sends results back within one shared communication window.

The bundled DeepGEMM backend accepts **2A2F and 4A4F**. Previous
[2A2F results](../support.md#ascend-950dt-results) cover the original CANN
backend. Both Flash models need A5 validation with the new operators.

## Build and operator dependencies

Build and install the [Ascend 950 extension and JIT headers](../../csrc/npu/README.md#ascend-950-asynchronous-megamoe)
on the [pinned runtime](../installation.md#ascend-npu-installation).
Keep the CANN compiler available for cold builds. All ranks must use
the same [transport and link settings](../configuration.md#ascend-950-megamoe-operator-settings).
The default URMA paths need the node inventory at `AFD_DG_ROOTINFO`
(default `/etc/hccl_rootinfo.json`).

Use one wheel for both checkpoints and both topologies. The connector
passes the configured role counts to precompilation and buffer setup.
It reads the model dimensions from the checkpoint and binds the layer
table after loading. With two FFN ranks, each holds twice as many routed
experts as on four FFN ranks. Budget device memory for weight conversion
as well as the resident weights and communication window.

| Checkpoint | Hidden size | Expert intermediate size | Routed experts | Top-k | Experts per F (2A2F / 4A4F) |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4 Flash | 4096 | 2048 | 256 | 6 | 128 / 64 |
| V4.1 Flash | 5120 | 2304 | 384 | 6 | 192 / 96 |

Size each slot for a full unsplit Attention step. Profiling and decode
can use one slot even with DBO enabled. The default build
(`AFD_MAX_MBT=32768`) has 16384 rows per slot. At TP1, build with
`AFD_MAX_MBT=65536` for `--max-num-batched-tokens 32768`.

## Configuration contract

For a four-card V4 Flash launch, select `mega-2a2f-tp1` or
`mega-2a2f-tp1-dbo` in the [E2E matrix](MEGA_QUALIFICATION.md#model-e2e-matrix).
For an eight-card launch template see the
[4A4F DSV4 Flash recipe](../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v4_flash/README.md).

Pass settings through `--additional-config` under `afd` (see the
[common configuration reference](../configuration.md)):

- `connector`: `"CAMAsyncMegaAFDConnector"`
- `async_dp`: `true`
- `compute_gate_on_attention`: `true`
- `num_attention_ranks`, `num_ffn_ranks`: both set to 2 or both set to 4. Each role's
  `DP x TP x PCP` must match its configured rank count (FFN uses PCP1).
- `connector_extra_config.attn_ranks_per_dp` (optional `int`): the number of Attention ranks
  in one DP replica (TP for V4, prefill CP for V4.1 with TP1).

Required vLLM / Ascend settings:

- `--enforce-eager` on both roles (no graphs, MTP or EPLB). MRV2 is native.
  V4-Flash on 950DT uses an FP8 indexer cache.
- `enable_fused_mc2=0`, static EP2 or EP4 with contiguous experts on one node,
  BF16 activations, native MXFP4 routed experts and one MXFP8 shared expert.
- On V4, plain TP partitions replicated token rows and gathers combined outputs;
  Attention `--max-num-batched-tokens` must be divisible by Attention TP.
  Attention-local SP is supported; disable SP on FFN. FFN uses TP1.

The [V4.1 Flash recipe](../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md) uses text-only
eager execution with TP1, PP1 and decode CP1. Attention can use prefill CP,
bounded decoder replay and Engram with two DBO microbatches. FFN uses PCP1.

### Native DBO

Enable `--enable-dbo` on **Attention only**, with two ubatches and native
prefill/decode thresholds of at least two tokens (for example
`--dbo-prefill-token-threshold 8 --dbo-decode-token-threshold 2`). Each Attention
ubatch publishes to its own slot in one HCCL window. Stage 1 can send before
stage 0 receives. A single FFN stream serves both slots. With DBO disabled
only slot 0 is used.

## Architecture and protocol

1. **Load weights once.** The model adapter in `deepseek_v4_mega.py` restores
   output-major projections from Ascend's post-load views. Attention assembles
   any TP-sharded shared weights in gate/up order. FFN keeps its local experts.
   `mega_weights.py` pairs adjacent E8M0 scales and invokes the operator packer.
   Both roles replace the original parameter storage with packed projections.
2. **Agree before serving.** All ranks check their sorted layer IDs and
   preparation status before HCCL setup. `AsyncMegaBuffer` checks the model
   shape and link settings before registering its window. Each layer slot
   selects one shared expert on A and the matching routed partition on F.
3. **Send.** `AFDAsyncMegaMoERunner` routes local rows, including hash layers.
   The connector MXFP8-quantizes each local input, copies scales and routes
   into the acquired slot and publishes its generation, layer and row count.
   Plain TP keeps equal shard sizes for all-gather. Padding rows have zero
   activations and weights and expert IDs of `-1`, so Send and Recv skip
   their routed experts. Even a fully padded shard publishes its ticket.
   A zero-row step also carries a valid generation.
4. **Run experts.** The FFN worker queues up to eight calls in stream order.
   Each claim selects published work on the device. A single-rank DP can
   merge ready slots for the same layer. A multi-rank DP supplies all its
   shards for the same slot, layer and generation.
5. **Receive.** After the DBO yield, the sending ubatch consumes its ticket.
   Recv computes the shared expert and adds the routed results once.
   Plain TP gathers completed rows. Slot reuse waits for the prior Recv event.
6. **Close.** Each A checks for unconsumed tickets and waits for the last
   Recv event on each used slot. Only then does it publish its host drain
   flag and post a device close. F continues serving until all A ranks drain, then
   stops submission and waits for queued calls. The operator releases the
   window after all participating ranks finish. A missing peer causes a timeout and
   the worker retains the window.

## Host regression checks

Run the CPU/host tests (with Torch and vLLM installed, no vLLM-Ascend needed):

```bash
python -m pytest -q \
  tests/unit/connectors/npu/async_mega \
  tests/unit/connectors/npu/test_mega_layers.py \
  tests/unit/connectors/npu/test_mega_topology.py \
  tests/unit/model_executor/npu/test_mega_weights.py \
  tests/unit/model_executor/models/test_deepseek_v4_mega.py \
  tests/unit/model_executor/models/test_mega_moe_runner.py \
  tests/unit/v1/worker/npu/test_async_mega_ffn_model_runner.py \
  tests/unit/package/test_mega_build_files.py
```

The [hardware cases](MEGA_QUALIFICATION.md#evidence-status) exercise service
shutdown and device release. Host checks alone cannot verify NPU kernels,
FP4 format-cast numerics or HCCL teardown.

### A5 device acceptance checks

After rebuilding the extension on A5, run the [2A2F and 4A4F matrix](MEGA_QUALIFICATION.md#model-e2e-matrix).

- Check repeated slot reuse, empty routes and uneven TP publication.
- Verify output accuracy against the reference and continued progress with DBO
  both disabled and enabled, across TP1/TP2 and FlashComm1 off/on where
  supported.
- With DBO enabled, send work only to stage 0, then only to stage 1, and verify
  that the active stage returns results while the other stage has no work.
