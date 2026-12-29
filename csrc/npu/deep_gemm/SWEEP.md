# MegaMoE 单层每条路由卡时

## 场景

测试使用同一 Ascend 950DT 容器。原版为镜像内 `deep_gemm`，异步版从独立的 64K 测试构建加载 `afd_deep_gemm`。脚本只测合成单层，H=5120，I=2304，384 个 FP4 路由专家，一个 FP8 共享专家，预量化输入，Top6，clamp=10，路由权重乘 1.5。均衡路由，所有 token 的 6 条路由均有效。计算包含共享专家和归约，分母只计 Top6 路由。不包含上游激活量化、Gate、Attention、CP 切分、加载、编译及分配。

T 指每个输入 rank 的实际行数。默认 128 到 65536，每次翻倍。每份完整输入独立提交，每张 A 一次发送 T 行。每对含两份，表中按一份归一化。

| mode | 物理卡 | 每份输入 | 每份路由数 | 每F处理逻辑DP次数 | 每次每专家有效行数 |
|---|---|---:|---:|---:|---:|
| ep4 | 同步 DP4 EP4 | 4T | 24T | 1 | T/16 |
| ep8 | 同步 DP8 EP8 | 8T | 48T | 1 | T/8 |
| cp4 | 异步 DP1 CP4 + EP4 | 4T | 24T | 1 | T/16 |
| cp2 | 异步 DP2 CP2 + EP4 | 4T | 24T | 2 | T/32 |
| cp1 | 异步 DP4 CP1 + EP4 | 4T | 24T | 4 | T/64 |

以 T 相同的行比较每个输入 rank 的固定负载。若要固定整组输入量，将异步 T 和同步 EP8 的 T/2 配对。这样每个专家的总行数一致，EP8 每卡只有 48 个路由专家。两种配对都保留在 comparisons.csv。固定整组输入不保证 token 内容完全相同。EP4 的两套确定性输入对应两个窗口，连续计时复用第 0 套，EP8 的两个半组分别使用这两套。EP8 将各 EP4 权重沿专家轴等分，保持专家到权重的对应关系。

## 复现

在仓库根目录先通过普通 CPU 作业运行下列命令。输出 `BS_BUILD` 目录包含独立的主机扩展、测试头文件和九份设备 JIT 产物。常规扩展维持 4096 行、16 位行数字段。测试扩展启用每 A 65536 行、19 位行数，能表示 CP4 聚合的 262144 行。每卡注册 10945036288 字节的对称区。测试构建路径须与编译时保持一致。变更源文件后重新编译。

```bash
bash csrc/npu/deep_gemm/build_sweep.sh
```

在八卡可用时运行下列命令。在 V6 上由 `./relay run afd-dg-megamoe --npu --wait --timeout 3600 --env BS_BUILD=实际路径 -- bash csrc/npu/deep_gemm/sweep_bs.sh` 提交。脚本打印 RUN_DIR。可选参数 `--rows 128 4096 65536`、`--rounds 3`、`--pairs 12`，可用环境变量 BS_MODES 指定空格分隔的模式列表。

```bash
BS_BUILD=/path/from/build_sweep bash csrc/npu/deep_gemm/sweep_bs.sh
python3 -B csrc/npu/deep_gemm/sweep_report.py "$RUN_DIR/raw.zip" --out stats
```

汇总只需要标准库。可依次传入初测与复测的多个归档，须恰好包含一套完整的 EP4 参考。重复模式按有效样本数加权合并，per_run.csv 记录各作业独立统计。summary.csv 的稳定性标志按所有轮次的极差计算，另列两次作业均值的差异及末次作业自身是否稳定。

## Combine 无损压缩

运行 `bash csrc/npu/deep_gemm/build_sweep.sh` 重建，设置其输出的 `BS_BUILD`。以下命令模拟 DP4/CP1、MBT = 32K 的两个满载槽。每次只对比同一种回写方式下压缩开关的差异。

```bash
(
    set -e
    export BS_MODES="ep4 cp1" AFD_DG_FFN_PROFILE=0
    export AFD_DG_DISPATCH_TRANSPORT=urma AFD_DG_DISPATCH_MESH_AIVS=8
    export AFD_DG_DISPATCH_P1_AIVS=0 AFD_DG_SOURCE_ORDER=interleaved
    export AFD_DG_COMBINE_MESH_AIVS=0 AFD_DG_COMBINE_INFLIGHT_GROUPS=1
    export AFD_DG_SEND_BUCKET=0 AFD_DG_EARLY_REDUCE=0 AFD_DG_DISPATCH_DEDUP=0
    for transport in mte urma; do
        export AFD_DG_COMBINE_TRANSPORT="$transport"
        export AFD_DG_COMBINE_P1_AIVS=0
        if [[ $transport == urma ]]; then export AFD_DG_COMBINE_P1_AIVS=8; fi
        for compress in 0 1; do
            AFD_DG_COMBINE_COMPRESS="$compress" bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384
        done
    done
)
```

- **正确性**　开启压缩后，计时之外逐槽比对所有输出行和同次运行的 Native EP4 参考输出的 SHA-256。随后交换两个槽的输入，检查 A 和 F 并发执行时的完整输出与领取记录。
- **载荷**　`stats/summary.csv` 的 `combine_packed_rows` 和 `combine_raw_rows` 来自计时结束后一次校验的四张 A、每卡两个槽。`combine_fallback_pct` 是按 BF16 原样传输的行数占比，低于 4,096 行的槽全部原样发送。`combine_bytes_per_route` 按 7,808 B 和 10,240 B 加权，不含控制消息和链路开销。`fanout` 模式只统计 A0 最后一个槽的校验结果。
- **性能**　按 `combine_compress` 分组，对照 `ffn_ms`、`recv_ms` 和 `card_ns_route`。URMA 需要[额外的本地读写](ASYNC.md#额外开销)。`AFD_DG_FFN_PROFILE=2` 时，`push_load` 包含读取、编码和回退判断，`push_store` 在 URMA 下含本地写入指令，`push_write` 对应描述符准备。流水可以重叠，以算子实际耗时和端到端吞吐量判断效果。

## A 侧提前规约

按上节重建一次，填入新输出的 `BS_BUILD`。下面按 DP4 CP1、MBT 32768、两槽等分对应的每槽 16384 行做开关对照，保持已有的链路分配。切换到 MTE 回写前将 URMA 专用的回写核数和在途组数恢复为默认值。

```bash
(
    set -e
    export BS_BUILD=/path/from/build_sweep BS_MODES="ep4 cp1"
    export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_FFN_PROFILE=0
    for early in 0 1; do
        AFD_DG_EARLY_REDUCE="$early" bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384
    done
)
```

- **精度**　原有检查用 EP4 输出比对采样行。开关为 1 时，计时结束后再交换两个槽的输入，连续提交两次 Send 和两次 Recv，F 同时执行。脚本校验两个槽的完整输出与交换前对应结果逐位一致，并检查 F 的领取记录。通过后各 rank 的原始记录包含 `concurrent_recv_checked=true`。
- **性能**　在 `stats/summary.csv` 中按 `early_reduce` 对比 `cp1` 的 `recv_ms` 和 `ffn_ms`。分段计时时 F 在 Recv 启动前已结束，`recv_ms` 反映规约与共享专家计算的重叠效果，`ffn_ms` 包含进度发布开销。并发校验不计时。F 逐步回传期间的整体收益看[端到端吞吐](../../../recipe/npu/va035/README.md#a-侧提前规约)。

## A 侧路由分桶

`AFD_DG_SEND_BUCKET` 默认 `0`，设为 `1` 后仅在每个 A 槽实际输入至少 5120 行时启用[路由分桶](README.md#a-侧路由分桶)。按上节重建一次并填入 `BS_BUILD`。下例对每组 Dispatch 和去重配置各跑一对开关对照，固定 URMA Combine。也可独立改为 MTE Combine。

```bash
(
    set -e
    export BS_BUILD=/path/from/build_sweep BS_MODES="ep4 cp1"
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_FFN_PROFILE=0
    for dispatch in mte urma; do
        export AFD_DG_DISPATCH_TRANSPORT="$dispatch"
        for dedup in 0 1; do
            export AFD_DG_DISPATCH_DEDUP="$dedup"
            for bucket in 0 1; do
                AFD_DG_SEND_BUCKET="$bucket" bash csrc/npu/deep_gemm/sweep_bs.sh \
                    --rows 4096 5120 16384 32768
            done
        done
    done
)
```

在各次运行的 `stats/summary.csv` 中对比相同行数的 `cp1`。先核对 EP4 精度对照，再看 `send_ms` 和整层 `card_ns_route`。`send_bucket` 记录开关，`send_bucket_active` 按行数和门限判断本次路径。4096 行验证回退，5120 行验证门限。CP2、CP4 也按单张 A 的行数判断，Native 始终关闭。

若需核对去重清单，设置 `export AFD_DG_SEND_BUCKET=1` 后执行下节的 `fanout` 用例。该计时窗口排除了 A.Send，用于验证节省的读取行数。

## Dispatch 输入去重

先执行上面的 `build_sweep.sh` 重建一次，再填入输出的 `BS_BUILD`。固定 URMA Combine，分别对照 MTE 和 URMA Dispatch。默认 `AFD_DG_DISPATCH_DEDUP=0`，设为 `1` 后同一张 F 只从同一个 A 槽拉取一次该 token 的输入和 scale。每次切换在计时前预编译对应的 Send 和 FFN。

```bash
(
    set -e
    export BS_BUILD=/path/from/build_sweep
    export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved
    for dispatch in mte urma; do
        export AFD_DG_DISPATCH_TRANSPORT="$dispatch"
        for dedup in 0 1; do
            export AFD_DG_DISPATCH_DEDUP="$dedup"
            BS_MODES="ep4 cp1 cp2 cp4" AFD_DG_FFN_PROFILE=0 \
                bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384
            BS_MODES=fanout AFD_DG_FFN_PROFILE=2 \
                bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384 --active-f 1 2 4
        done
    done
)
```

第一项用 EP4 核对输出并测未打点性能。第二项在计时前从 A0 的 TopK 独立计算每张 F 的重复 token 数和可省读取数，开启去重时逐次核对设备计数。若同一 token 命中该 F 的 k 个专家，k 大于 1 时计一个缓存 token，节省 k−1 行跨卡读取。这里一行包含 5120 B 激活和 160 B scale。

- `stats/fanout.csv` 的 `mean_remote_rows_per_f` 为每张 F 每次有效任务的平均远端输入行数，`saved_read_pct` 为省下的行数占逻辑路由数的比例。两列仅在去重且详细打点时输出。`input_equiv_GB_s` 一直按原始路由数折算。
- `stats/ffn_pipeline.csv` 按 F 和归并条件分组。`mean_cached_tokens` 和 `mean_saved_reads` 按每次领取取均值。`dedup_prefill_cycles` 是采样 AIV1 从扫描清单到本卡缓存就绪的平均周期，已含在 `dispatch_progress_cycles` 中，`pull_issue_cycles` 只计随后按专家搬入输入环的下发时间。旧归档按关闭去重读取。

## 调整每轮 Dispatch 和 Combine 行数

`AFD_DG_DISPATCH_ROWS_PER_STEP` 和 `AFD_DG_COMBINE_ROWS_PER_STEP` 分别限制每个 AIV1 每轮调度最多拉取和回写的路由行数。两者独立，取 1 到 8 的整数，默认均为 2。每个满块 256 行，32 个 AIV1 各处理 8 行。取 2、4、8 时，每核分别需 4、2、1 次有效推进。尾块以当前核剩余行数为准。MTE 和 URMA 都生效，URMA 的在途块数和完成确认间隔保持不变。

Python 直接调用 `AsyncMegaBuffer` 和 `precompile_async` 时，可传 `dispatch_rows_per_step` 和 `combine_rows_per_step`，显式参数优先于对应环境变量。预编译和执行传入相同的值即可复用内核。

升级后先执行一次 `build_sweep.sh`，设置新的 `BS_BUILD`。运行时在八卡上使用相同的值。首次使用一组新参数时，计时前自动 JIT 编译 FFN，后续复用缓存。以下用单 A 来源实验固定 Combine 为 2，单独改变 Dispatch。

```bash
(
    set -e
    export BS_BUILD=/path/from/build_sweep BS_MODES=fanout
    export AFD_DG_DISPATCH_TRANSPORT=mte AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_FFN_PROFILE=1 AFD_DG_COMBINE_ROWS_PER_STEP=2
    for rows in 2 4 8; do
        export AFD_DG_DISPATCH_ROWS_PER_STEP="$rows"
        bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384 --active-f 1 2 4
    done
)
```

对照 `stats/fanout.csv` 的 `dispatch_wait_pct`、`mean_f_ms` 和 `stats/ffn_pipeline.csv` 的 `push_tail_cycles`。测回写时固定 Dispatch，改动 Combine。常规 `cp1`、`cp2`、`cp4` 扫描也使用这两个参数。结果记录 `dispatch_rows_per_step` 和 `combine_rows_per_step`。旧版拆分归档按 2/2 读取，不同配置分别汇总。Native 基线保持原调度。

## URMA 三路分流与 MTE 双路配置

每张 F 的同一组 32 个 AIV1 负责读和写。两个方向独立分配核数，每个方向的 Mesh 和 P1 核数之和最多为 32，其余核走 P2。下例按 Mesh/P1/P2 顺序分配，Dispatch 用 12/6/14，Combine 用 11/5/16。这是一组测试配置，尚未测定最优比例。省略核数参数时沿用原有传输配置。Native 对照保持不变。

| 运行时参数 | 默认值 | 取值和作用 |
| --- | --- | --- |
| `AFD_DG_DISPATCH_TRANSPORT` | `mte` | 全部读核统一使用 MTE 或 URMA。 |
| `AFD_DG_DISPATCH_MESH_AIVS` | `auto` | URMA 用前 N 核读 Mesh，`auto` 对应 0 核。MTE 的 `auto` 沿用默认建联，显式 N 将单路径核数平分到两个核域，其余走多路径。 |
| `AFD_DG_DISPATCH_P1_AIVS` | `0` | 紧接 Mesh 的 N 核读 P1。非零值要求 URMA Dispatch。 |
| `AFD_DG_COMBINE_TRANSPORT` | `mte` | 全部写核统一使用 MTE 或 URMA。 |
| `AFD_DG_COMBINE_MESH_AIVS` | `0` | 前 N 核写 Mesh。非零值要求 URMA Combine。 |
| `AFD_DG_COMBINE_P1_AIVS` | `0` | 在剩余写核中均匀选 N 核写 P1。非零值要求 URMA Combine。 |

显式 MTE 在同一次建联中申请两个指向同一块 GM 的地址。主路请求 `pathMode=1`，备用路请求 `pathMode=2`。多路径由硬件选路。`16` 对应核 0–7、16–23 走主路，其余走备用路。`9` 对应两个核域各分 5、4 个主路核。切换比例无需重编译。对照脚本在显式 MTE 下设置 `HCCL_OP_EXPANSION_MODE=AIV` 并取消 `HCCL_NPU_SOCKET_PORT_RANGE`。对比双路本身时应使用同样建联的 0、16、32 三档。

URMA 使用单跳 UBC_CTP 队列和交换网络队列，指定平面时按 `/etc/hccl_rootinfo.json` 中的 EID 匹配。MTE 配对本身无需指定 P2 EID。物理端口统计需要这个文件，可用 `AFD_DG_ROOTINFO` 覆盖路径。

先按[精度步骤](ASYNC.md#验证-urma-三路分流与-mte-双路配置)验证，再执行一次 `bash csrc/npu/deep_gemm/build_sweep.sh`。把输出的 `BS_BUILD` 填入下例。改变比例无需重建扩展。首次切换传输方式或启用 URMA 直连时会在计时前准备相应的 FFN 内核。

```bash
(
    set -e
    export BS_BUILD=/path/from/build_sweep BS_MODES=fanout
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=1
    export AFD_DG_DISPATCH_TRANSPORT=urma AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_DISPATCH_MESH_AIVS=12 AFD_DG_DISPATCH_P1_AIVS=6
    export AFD_DG_COMBINE_MESH_AIVS=11 AFD_DG_COMBINE_P1_AIVS=5
    export AFD_DG_COMBINE_INFLIGHT_GROUPS=1 AFD_DG_DISPATCH_DEDUP=0
    bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384 --active-f 1 2 4
)
```

保留同一份构建，用以下命令复测原来的两路配置。

```bash
(
    set -e
    export BS_BUILD=/path/from/build_sweep BS_MODES=fanout
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=1
    export AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_COMBINE_INFLIGHT_GROUPS=1 AFD_DG_DISPATCH_DEDUP=0
    export AFD_DG_DISPATCH_P1_AIVS=0 AFD_DG_COMBINE_MESH_AIVS=0
    for transport in urma mte; do
        export AFD_DG_DISPATCH_TRANSPORT="$transport"
        for pair in auto:0 0:0 32:0 16:0 16:8; do
            export AFD_DG_DISPATCH_MESH_AIVS="${pair%:*}"
            export AFD_DG_COMBINE_P1_AIVS="${pair#*:}"
            bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384 --active-f 1 2 4
        done
    done
)
```

`auto:0` 保留该传输方式的默认选路。保持回写参数为 0，对比 `0:0`、`32:0` 和 `16:0`，再用 `16:8` 单独观察双平面回写收益。核对 `stats/fanout.csv` 和 `stats/ffn_pipeline.csv` 的耗时及 AIC 等待。详细打点只采样 0 号 AIV1，混合读取时该核走 Mesh。常规 `cp1`、`cp2`、`cp4` 同样支持四个核数参数。不同分配比例的归档应分别汇总。

## 调整 URMA Combine 在途组数

`AFD_DG_COMBINE_INFLIGHT_GROUPS` 控制每张 F 卡上每个 AIV1 的回写队列。每处理 16 个输出 M 块请求一次完成确认，尾组按实际块数确认。默认 1 时，上一组确认后才能发下一组。设为 2 时，等第一组回执期间可以继续发第二组。输出环形缓冲区共 48 块，最多允许 3 组。Mesh 对每组涉及的每张 A 分别请求回执。收到全组回执后按提交顺序释放对应的输出块，FFN 返回前等待所有组完成。

这个参数保持每轮行数、分组大小和队列数不变。额外的组可利用等待回执时的发送空档，也会占用更多队列项。链路繁忙时，排队可能拉长回写尾部或影响 Dispatch。MTE Combine 只接受 1。Native 保持原调度。

Python 调用可向 `AsyncMegaBuffer` 和 `precompile_async` 传入 `combine_inflight_groups` 覆盖环境变量。独立精度测试先按[精度验证步骤](ASYNC.md#验证-urma-dispatch-与-combine)执行一次 `build_async.sh`，然后运行以下命令，核对 `equal_summary.json` 的 `combine_inflight_groups` 和逐元素比对结果。

```bash
AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_COMBINE_INFLIGHT_GROUPS=2 bash csrc/npu/deep_gemm/compare_cp.sh
```

性能测试升级后先运行一次 `build_sweep.sh`。八个 rank 取相同值，切换组数时按需 JIT 编译 FFN。以下固定每轮行数为 2/2，分别测试 1、2、4 张 F 同时访问 A0。

```bash
(
    set -e
    export BS_BUILD=/path/from/build_sweep BS_MODES=fanout
    export AFD_DG_DISPATCH_TRANSPORT=mte AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_DISPATCH_ROWS_PER_STEP=2 AFD_DG_COMBINE_ROWS_PER_STEP=2
    export AFD_DG_FFN_PROFILE=1 AFD_DG_SOURCE_ORDER=interleaved
    for groups in 1 2 3; do
        export AFD_DG_COMBINE_INFLIGHT_GROUPS="$groups"
        bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384 --active-f 1 2 4
    done
)
```

按 `active_f` 对齐各次 `stats/fanout.csv`，查看 `combine_inflight_groups`、`mean_wave_ms` 和 `mean_f_ms`。`mean_peak_write_groups` 是每次 F 领取任务时采样核的未确认组数峰值的均值，`write_window_full_per_block` 是窗口满且还有块要发时的写 CQ 轮询未命中总次数除以总块数。用 `stats/ffn_pipeline.csv` 的 `push_tail_cycles`、`ring_wait_pct` 和 `dispatch_wait_pct` 核对尾部和等待变化。旧版拆分归档按 1 组读取，两个新计数器的零值表示当时未采集。常规 `cp1`、`cp2`、`cp4` 扫描也支持此参数。

## AIV 与 CCU 纯通信带宽

**用 `--suite dg` 测真实的逐行通信。** 固定 A0，依次让 F4、F4–5、F4–6、F4–7 同时访问 A0。每张 F 的数据量固定，分别测 Dispatch 和 Combine。重点比较 A0 总带宽、平均每张 F 的带宽和 UB 端口采样值。

在仓库根目录执行。使用单机八卡 950DT，设备 0–7 保持原顺序。需要 DG 实验环境中的 torch、torch_npu、CANN 开发包、C++20 编译器及 msprof。CCU 另需 CANN 的 HCOMM CCU 开发头文件和运行库。脚本在新输出目录下独立编译测试扩展，无需 `BS_BUILD` 或模型权重。共享机器请按[八卡独占和监控示例](../../../tests/npu/OPERATOR_BENCHMARKS.md#a5-communication-bandwidth)运行。

```bash
source csrc/npu/deep_gemm/env.sh
# 快速检查三条路径的建链、提交和数据校验
python3 -m tests.npu.mega_comm_bandwidth --suite dg --active-f 1 4 \
  --warmup 1 --iterations 8 --rounds 1 --profile off

# 完整 1A1F 至 1A4F，先计时，再采集端口
python3 -m tests.npu.mega_comm_bandwidth --suite dg

# 只比较两种 AIV 拉取方式，轮换全部 15 种 F 组合
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines mte urma \
  --directions dispatch --all-subsets
```

### 核对端点和端口

先看 `summary.txt` 的 F4–7 到 A0。对照各协议选中的 A0 目标 EID、端口组和 HCCL 提供的候选链路。Dispatch 从 A0 拉取，查看 **A0 TX**。Combine 写入 A0，查看 **A0 RX**。

```bash
# 仅读机器配置，无需 torch、编译器或 NPU
python3 -m tests.npu.mega_comm_topology --static-only

# 同一台机器同一设备顺序，在八卡独占窗口内执行
source csrc/npu/deep_gemm/env.sh
python3 -m tests.npu.mega_comm_topology --output build/comm-topology

# 已有带宽实测时可同时汇总逐端口数据，双 URMA 配置使用 64 条队列
python3 -m tests.npu.mega_comm_topology --urma both \
  --ports-csv build/comm-run/ports.csv --output build/comm-topology-both
```

默认读取 `/etc/hccl_rootinfo.json` 及其 `topo_file_path`。可用 `--rootinfo` 和 `--topo` 指定副本，仅影响配置解析。在线模式使用仓内 DG 后端和 2 MiB 测试窗口实际建链，不加载权重。先采集八卡 HCCL 图，再记录传给 MTE 和 URMA 的建链参数。CCU 会单独建域并记录自己选中的端点，`--ccu-layer-index` 默认 1。仅核对 AIV 时可用 `--skip-ccu`。

| 文件 | 核对内容 |
| --- | --- |
| `inventory.csv`、`edges.csv` | 物理卡、拓扑 local ID、网络层、实例、平面、EID 覆盖的端口、Mesh 直连对端 |
| `links.csv`、`dg-*.json` | 每个 rank 对各 peer 的候选链路和返回顺序、各层拓扑、HCOMM 枚举端点及查询状态 |
| `routes.csv` | MTE、URMA 和 CCU 实际建链的源、目标端点及其配置端口组 |
| `queues.csv` | URMA 队列、AIV1 所属核组、方向、本地端点、建链对端及握手用的 socket 端口 |
| `a0_traffic.csv` | 指定 `--ports-csv` 后汇总每个测试用例的 A0 逐端口速率和最忙端口占比 |

常规 DG 路径对每个 peer 取 `layers[1]` 上第一条 UBC_CTP 链路，要求它们指向相同的本地端点，再用该端点创建所有 URMA 队列。`--urma combine`（默认）或 `dispatch` 均创建 32 条。`both` 下 Combine 用 0–31，Dispatch 用 32–63。每个 AIV1 按核组编号取队列，按实际 peer 从表的前 7 项取目标信息。`bootstrap_peer` 仅描述建链对端，队列可向其他目标投递。

同一个 EID 可以覆盖多个物理端口。即使看到两组端口，仍需核对同一对卡、同一层的可用链路及两端端口组。当前 DG 没有按 24 和 8 分配两组队列。端口实际负载看带宽实验的 `ports.csv`。msprof 的数字端口 ID 与拓扑端口名需按机器映射核对，脚本分别保留两套编号。最忙端口占比只对已采样的端口计算，判断饱和还需知道对应端口的单向容量。

每次使用新输出目录。`report.zip` 包含摘要、配置、脱敏后的端点及上述表格，保留原始编译和运行日志在本机。缺少配置、建链失败或端点无法映射时返回非零并保留已采集结果。静态模式只报告配置。

### DG 逐行通信

每张 F 处理 96 个专家，每个专家 256 行。沿用 `compare_equal.fill` 的 A0 槽 0 路由种子 35000，16,384 个 token、TopK 6、384 个专家，专家内按 token 排序。三条路径使用相同地址表对应的输入与回写位置，重复路由逐条传输，关闭去重。

| 路径 | Dispatch，F 从 A0 拉取 | Combine，F 向 A0 回写 |
|---|---|---|
| AIV MTE | 每行分别搬 5,120 B FP8 和 160 B scale，经 UB 写入 F 的 GM | 每行从 F 的 GM 经 UB 写回 10,240 B BF16 |
| AIV URMA | 每行两次 READ，每核最多 4 个块在途 | 每行一次 WRITE，每 16 块等一组回执，最多 1 组在途 |
| CCU | 每行两次 UBC_CTP READ | 每行一次 UBC_CTP WRITE |

- **AIV** 直接调用 [DG 的通信循环](afd_deep_gemm/include/deep_gemm/async_mega_ffn.hpp)。每张 F 启动 32 组核，只让 32 个 AIV1 工作。核 i 处理块内第 i、i+32、… 行，每轮推进 2 行。保留地址计算、MTE 多级缓冲、进度发布、URMA 描述符和回执。单向测试使用一套 32 条队列。
- **CCU** 参考 [lqy16 的 CCU 建链和注册实现](https://github.com/lqy16/afd-plugin/blob/41e950e4/csrc/npu/deep_gemm/aicpu/ccu.cpp)，由每张 F 向 A0 投递一个逐行任务，每 32 行收齐事件后再推进。地址表预先写入 F 的注册窗口。CCU 的分组和事件开销计入耗时。默认选 DG 的网络层索引 1，可用 `--engines ccu --ccu-layer-index 0` 单独测另一层。建链、编译或执行失败时保留错误，禁止回退到集合通信。
- **计时边界** 从选中 F 的设备 Event 开始，至最后一次搬运或回执完成。路由生成、准备数据、建链、预热、主机同步和校验在计时外。A0 只提供窗口。测试跳过任务领取、GEMM、激活量化、对计算结果和可复用输入槽的等待、A 侧归约。每个方向独立运行，可与下节带计算的 `fanout` 对照。
- **校验** 在完整运行前先读 48 块，核对环形缓冲区的前半批。完整 96 块后核对覆盖后的后半批。Combine 检查 A0 的全部 TopK 位置，未启用的 F 对应位置必须保持为零。每轮清空目标区并逐字节检查最后一次结果。

### URMA 三路通信单测

以下命令同时覆盖 1A1F 到 1A4F，分别测 Dispatch、Combine 和双向并发。沿用上文的八卡独占保护。加 `--plan-only` 可在主机预览测试矩阵。

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid \
  --dispatch-transport urma --combine-transport urma --active-f 1 2 3 4 \
  --directions dispatch combine duplex --dispatch-mesh-aivs 12 --dispatch-p1-aivs 6 \
  --combine-mesh-aivs 11 --combine-p1-aivs 5 --profile off --check-ports \
  --output build/comm-urma-three
```

- 只测读取时选 `--directions dispatch` 并去掉两个写核参数。只测回写时选 `--directions combine` 并去掉两个读核参数。单测通过命令行传核数，独立于单算子和端到端环境变量。
- `--dispatch-mesh-aivs` 和原来的 `--mesh-aivs` 等效，可传多个值。`--combine-p1-aivs` 也支持多值。每次运行固定一个 `--dispatch-p1-aivs` 和一个 `--combine-mesh-aivs`，默认均为 0。指定非零读 P1 核数并省略读 Mesh 核数时，读 Mesh 为 0。
- `summary.csv` 中的 `mesh_aivs` 表示 Dispatch 的 Mesh 核数。`dispatch_p1_aivs`、`dispatch_p2_aivs` 和 `combine_{mesh,p1,p2}_aivs` 记录其余分配。脚本会为指定的回写分配补一组全 P2 回写对照。先在 `port_flits.csv` 核对分流，再去掉 `--check-ports` 换目录测带宽。

### Mesh 与交换网络混合 Dispatch

这组单测用于判断同一张 A 供数时，混合读取能否缩短 Dispatch，以及加入 URMA Combine 后收益能否保留。复用正式算子的建链和读写循环。

在仓库根目录加载 `env.sh`，沿用本节的八卡独占保护。将保护命令中 `--` 后的部分替换为下列命令。输出使用新目录。

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid --dispatch-transport urma \
  --active-f 1 2 3 4 --mesh-aivs 0 8 16 24 32 \
  --profile off --output build/comm-hybrid
```

`hybrid` 在一种传输方式内分配链路。`--dispatch-transport urma`（默认）在读 P1 为 0 时按前 N 核 Mesh、其余 P2 分配。`--dispatch-transport mte` 按两个核域分配单路径和多路径。`--mesh-aivs` 默认扫描 0、8、16、24、32。每核仍负责完整 M 块中的 8 行，各比例复用同一批连接。`hybrid.csv` 中 `mesh_aivs`、`switched_aivs` 记录配置核数，MTE 对应单路径和多路径。

| `--directions` | Dispatch | Combine |
|---|---|---|
| `dispatch` | 逐个比例拉取 FP8 和 scale | 关闭 |
| `combine` | 关闭 | 默认用 URMA，按回写比例各测一次。选 MTE 后按每个读核配比分别测回写 |
| `duplex` | 逐个比例拉取 FP8 和 scale | 同一批 32 个 AIV1 同时推进所选回写方式 |

默认三项都测。加 `--plan-only` 可离线检查组合。并发时预填独立的 BF16 输出和回写地址，同一个核函数内每轮先推进读取，再推进回写，每个方向每轮最多两行。URMA 读写使用独立队列，MTE 读取使用独立映射。两个方向完成后才结束计时，逐字节校验两个输入缓冲区和 A0 的回写结果。这里不模拟 GEMM 产生输出的节奏。

- **选路。** 默认 `--combine-transport urma`。测试 MTE 双路回写时同时指定 `--dispatch-transport mte --combine-transport mte`，省略 `--combine-p1-aivs`。每档单独测读、写、双向，`hybrid.csv` 使用相同的核数配比匹配三者。
- **先看单向。** `report.zip` 内的 `hybrid.csv` 按 F 组合、读核分配和采样模式匹配三组实验。比较 `dispatch_us` 与两端的纯路径结果，再比较 `duplex_us`。只有三项齐全时才生成对应对照行。若只测单项，查看 `summary.csv`。
- **再看并发。** `serial_over_duplex` 为两次独立耗时之和除以并发耗时，越大表示相对串行节省越多。`duplex_over_slower` 为并发耗时除以两个独立耗时的较大值，接近 1 表示整轮用时接近单独跑较慢的一项。两者都包含投递开销和尾部等待。
- **带宽口径。** 同一 `duplex` 样本在 `summary.csv` 和 `rounds.csv` 按方向各占一行。分子分别为每张 F 读 123.75 MiB 和写 240 MiB 乘活跃 F 数，分母共用最慢 F 完成双向工作的单次用时。两行耗时只计一次。两项速率按固定字节比变化，代表整轮有效吞吐。判断哪个方向受影响时还要对照独立测试和端口采样。`min_overlap_pct` 仅衡量多张 F 的计时窗口重合程度。

### 物理端口验证

先独占八卡运行下列诊断。通信单测会自动构建。`--profile off` 下也能采集端口计数。

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid \
  --dispatch-transport mte --combine-transport mte --mesh-aivs 0 8 16 24 32 \
  --active-f 1 4 --check-ports --profile off --output build/comm-paired-mte
```

- **采集范围**　每个样本对应一个配置和一张活跃 F 卡。预热完成后、计时轮次开始前读取一次，全部轮次完成后再读取一次。按 [华为云 A5 监控说明](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0012.html) 使用 `hccn_tool -g -stat -i <物理卡号> -u <UDie> -p <端口>`，只读业务 FLIT。测试环境内需能执行该命令。`AFD_DG_HCCN_TOOL` 可指定可执行文件路径。
- **端口归类**　按 ACL 解析的物理卡号在 rootinfo 查找端口，层 0 的 7 口归 Mesh，层 1 的两口归 P1、六口归 P2。如 ACL 无法获取物理卡号，可用 `AFD_DG_PORT_DEVICES=0,1,2,3,4,5,6,7` 指定实际物理卡号，顺序为 A0–A3、F0–F3。端口映射冲突、计数缺失或回退时保留错误信息，诊断返回失败。
- **判读**　`report.zip` 中 `flits/case-*-r*.json` 保存逐端口起止计数，`port_flits.csv` 按 `scope` 的 case 编号关联 `summary.csv`。`port_flits_by_port.csv` 按物理卡和 `UDie/端口` 列出各口增量及其占本卡同方向总量的百分比。单测 Dispatch 看 F 的 RX，Combine 看 TX。Mesh 占比为对应方向 Mesh 增量除以 Mesh、P1、P2 增量之和。等行数单向 URMA 对照分别检查 Mesh、P1、P2，MTE 检查 Mesh。每条受检路径的目标占比为该路径核数除以 32，容差为 5 个百分点，分配了核的路径必须有流量。`matched` 表示符合预期。`unverified` 需检查计数、物理选路或其他任务干扰。该阈值是实验判据。FLIT 比例与有效载荷 GB/s 分开统计。
- **混合负载**　双向、单算子和端到端的 RX/TX 含控制流量，核间有效行数也可能不同。`observed` 只报告实测值。`--profile only` 的 `ports.csv` 仍来自 msprof，独立于上述统计。

单算子在重建 `BS_BUILD` 后设置 `AFD_DG_PORT_CHECK=1`。`sweep_bs.sh` 按模式、每 A 行数、F 卡采集整个 shape（含预热），在 `RUN_DIR` 输出 `port_flits.csv`、`port_flits_by_port.csv`、`flits.zip`。fanout 的多档宽度在同一 shape 交替执行，核对端口时每次仅设一档。以下命令对照单 A 单 F 与单 A 四 F，运行前设置 `BS_BUILD`。

```bash
for width in 1 4; do
    BS_MODES=fanout AFD_DG_PORT_CHECK=1 AFD_DG_DISPATCH_TRANSPORT=mte \
        AFD_DG_DISPATCH_MESH_AIVS=16 AFD_DG_COMBINE_TRANSPORT=urma \
        AFD_DG_COMBINE_P1_AIVS=8 bash csrc/npu/deep_gemm/sweep_bs.sh \
        --rows 16384 --active-f "$width"
done
```

正式吞吐测量关闭端口采集。端到端用法见 [VA035](../../../recipe/npu/va035/README.md#urma-三路分流与-mte-双路配置)。

### IPC 映射诊断

**先核对 F 侧申请的两条通道是否分别设置了单路径和多路径属性，再看业务 FLIT 实际走了哪些端口。** 通信单测用 `--trace-ipc`，单算子用 `AFD_DG_IPC_TRACE=1`，默认都关闭。使用上文的独占八卡环境，加载 CANN 开发环境，确保 Linux 容器允许 `LD_PRELOAD`。诊断库在运行目录单独编译，只加载到拆分 DG 的 MTE 测试进程，采集范围为 `AsyncMegaBuffer` 初始化。正式计时请关闭诊断。

通信单测先对照全备用、各半、全主三档。三档共用同一次双路建联。选用 MTE 读写，便于和参考实验对照。

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid \
  --dispatch-transport mte --combine-transport mte --mesh-aivs 0 16 32 \
  --active-f 1 4 --trace-ipc --check-ports --profile off --output build/comm-ipc
```

单算子复用支持双路 MTE 的 `BS_BUILD`，用 CP1、32K、A0 发给四张 F。需要对照两条映射时分别改成 `0` 和 `32`，每次重启进程。

```bash
BS_MODES=fanout AFD_DG_IPC_TRACE=1 AFD_DG_PORT_CHECK=1 \
  AFD_DG_DISPATCH_TRANSPORT=mte AFD_DG_DISPATCH_MESH_AIVS=16 \
  AFD_DG_COMBINE_TRANSPORT=mte AFD_DG_COMBINE_P1_AIVS=0 \
  bash csrc/npu/deep_gemm/sweep_bs.sh --rows 32768 --active-f 4
```

通信单测的 `report.zip` 包含 `*/ipc/` 和端口结果。单算子在 `RUN_DIR` 分别输出 `ipc.zip` 和 `flits.zip`。即使检查失败，也先看归档中的 `ipc/issues.txt`。文件包含本机路径和虚拟地址，请在受信环境内分享。

| 文件 | 核对内容 |
| --- | --- |
| `libraries.csv`、`rankN.json`、`driver.json` | 从每个进程的 `/proc/self/maps` 取 HCCL、HComm、Runtime、ACL 和驱动用户态库的路径及 SHA-256。另列 `aclsysGetVersionNum` 的包版本和返回码、可读的 `version.info` 与 `npu-smi info` 版本行。空值表示未取得，跨机先比较实际加载文件的摘要。 |
| `rankN.tsv` | 每次调用的起止时间、线程、调用库、实现库和返回码。IPC key 用进程内编号关联，原值不落盘。`SetAttr` 的 `type/arg` 为属性类型和值，`ImportByKey` 的 `arg/address` 为 flags 和返回地址。另记录通道、peer、pathMode 和 HCCL 返回的窗口地址。 |
| `mappings.csv` | 看 rank 4–7 对 peer 0–3。双路时每对各有一行模式 1 和 2，地址应不同。A 侧的两个描述符都请求模式 1。 |

按[公开 HComm 实现](https://github.com/hicann/hcomm/blob/a6ab61bb70e2fb9f59f74202899384b83f279411/src/legacy/ascend950/unified_platform/resource/buffer/remote_rma_buffer.cc#L82-L130)，F 的 `pathMode=1/2` 对应 `aclrtIpcMemSetAttr` 的访问属性值 2/3。若出现 `set_failed`，先查返回码。部分兼容分支会在属性设置失败后继续导入。若出现 `no_set_observed`，检查 Runtime 版本与符号拦截情况。没有抓到调用时保留原始记录，避免把采集缺失判成回退。

只有同一进程的 key、顺序和地址都能对应时才关联。若 HCCL 地址包含额外偏移、地址重复或调用交叠，分别标为 `unmatched`、`ambiguous_va` 或 `overlap`。`set_and_import_ok` 表示属性和映射调用成功。物理分流以独立读写的 F RX、TX 端口增量为准。若双路与单独导入的行为不同，可给下文的 `--engines mte --paths p2` 加 `--trace-ipc`，分别在新进程中核对模式 0、1、2。

### URMA Combine 双平面回写

在同一个 1A4F 任务中，单独测回写能看到两组端口合用的带宽收益，加入 Dispatch 后再看两项工作能否更早完成。1A1F 作对照。沿用上文八卡独占保护，将 `--` 后的部分替换为以下命令。

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --engines hybrid --dispatch-transport urma \
  --active-f 1 4 --mesh-aivs 32 16 --combine-p1-aivs 0 4 8 12 32 \
  --iterations 256 --rounds 3 --profile off --output build/comm-planes
```

- **分配回写。** `--combine-p1-aivs N` 将每张 F 的 32 个 AIV1 中的 N 个分配给平面 1（两口），其余使用平面 2（六口）。取值 0 到 32。取 8 时，每四个核中有一个走平面 1，按端口数分配负载。取 32 可单独检查两口路径。脚本自动补上 0 作为六口基线。省略参数时沿用原单端点实现。
- **独立控制读取。** `--mesh-aivs 32 16` 分别测试全 Mesh 读取和一半 Mesh、一半交换网络读取。两组读核统一使用 `--dispatch-transport` 指定的方式。每个核仍处理每块中相同的 8 行，每张 F 回写 240 MiB。只测回写时用 `--directions combine` 并去掉 `--mesh-aivs`。将并发数改为 `--active-f 1 2 3 4` 可覆盖四种并发数。
- **建链。** 保持设备顺序 0–7。单测用 `/etc/hccl_rootinfo.json`（可用 `--rootinfo` 指定）核对每对 rank 的两条 CTP 链路，按两端 EID 匹配平面 2、平面 1，与枚举顺序无关。两个端点分别注册同一块 DG 通信内存。平面 2 保留原来的读写队列，平面 1 增加 32 条写队列。每个核从所选平面的表中取得队列和远端访问信息。所有比例复用同一批连接，建链时间不计入通信耗时。
- **判断收益。** 先看 `report.zip` 中 `combine_planes.csv` 的 `combine` 行，再看 `duplex` 行。同一批 F、同一读取比例下，以六口基线为参照。`time_saved_pct` 为耗时降幅，`bandwidth_gain_pct` 为有效回写带宽增幅，正值表示改善。并发组用两方向均完成的时间计速。用 `hybrid.csv` 对照各自的独立耗时，检查 `issues.txt` 和逐轮波动。要验证物理端口流量，在新目录用 `--profile only` 采集 A0 的 RX。

### 同一对端点下的 MTE 多路径与 URMA 对照

**先测六口平面，比较 MTE 强制多路径相对默认模式的带宽增幅，再与 URMA 对照。** Dispatch 和 Combine 分开计时。每张 F 仍由 32 个 AIV1 搬运 24,576 行，Dispatch 拉取 123.75 MiB，Combine 回写 240 MiB。只在单测构建中切换建链方式，保留 DG 的行地址、搬运粒度和并发方式。

在八卡独占窗口内，将以下命令放在设备保护脚本的 `--` 后。保持物理卡顺序 0–7，使用新输出目录。CANN 头文件需要提供 `HcclChannelDesc.ubMemAttr.pathMode`。

```bash
python3 -m tests.npu.mega_comm_bandwidth --suite dg --paths p2 \
  --active-f 1 4 --rounds 3 --profile both --output build/comm-paths
```

| `--paths` | 目标端点 | MTE 的 UB_MEM 映射 | URMA 的 UBC_CTP 建链 |
| --- | --- | --- | --- |
| `p2` | 交换网络平面 2，六口 | 默认 0、强制单路径 1、强制多路径 2 | 八卡建链，每卡 32 条队列 |
| `p1` | 交换网络平面 1，两口 | 默认 0、强制单路径 1、强制多路径 2 | 八卡建链，每卡 32 条队列 |
| `mesh` | 每对 A0–F 单口直连 | 强制单路径 1 | 每对 A0–F 独立建 32 条队列 |

用 `--paths p2 p1 mesh --active-f 1 2 3 4` 跑全量。只测读取可加 `--directions dispatch`，只测 MTE 可加 `--engines mte`。加 `--plan-only` 可离线预览组合。每种配置重启一组进程，在映射通信内存前指定端点和路径模式。脚本按网络层、跳数及两端 EID 匹配 HCCL 候选链路与 `/etc/hccl_rootinfo.json`（可用 `--rootinfo` 覆盖），检查双向一致性。每组的 `routes.csv` 记录候选序号、端点摘要和配置端口。

在 `report.zip` 中先检查 `issues.txt`，再按相同平面、方向和 F 卡组合读取 `paths.csv`。

1. **比较带宽。** `plain` 行横排四种配置。每轮取最慢 F 的设备耗时，跨轮取均值，用全部 F 的有效字节数除以该耗时。`multi_vs_default_bw_pct` 是强制多路径相对默认的带宽增幅，正值表示提升。结合 `rounds.csv` 检查波动和多卡重叠率。
2. **验证分流。** 在 `profile` 行查看各模式的 `*_a0_ports`。Dispatch 看 A0 发、各 F 收，Combine 看 A0 收、各 F 发。`ports.csv` 给出逐端口带宽。每卡该方向占比至少 1% 的端口计为活跃。默认与强制多路径若已使用同一批端口，可进一步比较各口的流量分布。
3. **核对两种引擎。** `port_check` 对照强制多路径 MTE 与 URMA（Mesh 用单路径）。`same_active_ports` 表示 A0 及每张 F 各自的活跃端口集合一致，数量也符合上表。Mesh 下 A0 期望每张 F 对应一个端口。`different_ports` 表示集合不同，`unexpected_count` 表示数量不符。`unverified` 表示缺少有效采样或仅做了计时，`missing_run` 表示缺少对照组。仅靠建链配置无法确认实际分流。

### HCCL 连续数据对照

省略 `--suite` 时保留原有 HCCL 测试。可用 `python3 -m tests.npu.mega_comm_bandwidth --suite collective` 显式运行。

AIV 和 CCU_SCHED 分进程运行相同的稀疏 `HcclAlltoAllV`。从 F4 开始依次加入 F5、F6、F7。每个对端的数据量取下节 `fanout` 的单个满载微批，每张 F 固定处理 24,576 条路由。

| 方向 | 每张 F 的有效数据量 | A0 侧观察指标 |
|---|---:|---|
| Dispatch，A0 发给各 F | 24,576 × 5,280 B = 123.75 MiB | UB TX |
| Combine，各 F 写回 A0 | 24,576 × 10,240 B = 240 MiB | UB RX |

HCCL 每轮按源卡、目标卡和轮次填充数据，计时后逐字节校验。只有这组连续通信支持 `--bytes-per-peer` 指定任意长度。

```bash
# 轮换所有 15 种 F 卡组合，检查是否只有特定卡对慢
python3 -m tests.npu.mega_comm_bandwidth --all-subsets

# 两个方向都用 64 MiB，固定 1:1 和 1:4
python3 -m tests.npu.mega_comm_bandwidth --active-f 1 4 --bytes-per-peer 67108864
```

### 结果与带宽口径

两套测试均默认预热 5 次，测 3 轮。普通轮连续通信 64 次，采样轮按传输量自动增加次数。输出目录由 `RUN_DIR` 指出。实机回传 `report.zip` 即可。原始 msprof 目录保留在本机，可用 `python3 -m tests.npu.mega_comm_bandwidth --report "$RUN_DIR"` 重新汇总。

- **先看 `summary.csv` 的 `observed`。** 默认先跑无采集的 `plain`，再跑 `profile`。后者按计时窗口内的设备任务核对执行引擎。DG 只检查选中的 F，HCCL 同时检查 A0。出现 AICPU、混合执行、缺少引擎或端口证据时，保留数据、写出 `issues.txt` 并返回非零。无采集轮只标记请求的模式，`observed` 为 `unverified`。用 `--profile only` 或 `--profile off` 可单独运行其中一项。
- **再看有效带宽。** `payload_GB_s` 按各轮有效字节总和除以各轮最慢活跃卡的设备 Event 时长之和计算。每条数据只计一次。`per_peer_GB_s` 为总带宽除以活跃 F 数。`rounds.csv` 保留逐轮结果。`wall_GB_s` 使用最早开始到最晚结束的主机时间跨度，包含启动偏差。DG 的 `min_overlap_pct` 为各轮 F 主机计时窗口交集与总跨度之比的最小值，低于 80% 会标记异常。可增大 `--iterations` 并检查 `events.csv` 中各张 F 的起止时间。
- **用端口采样对照。** `ports.csv` 保存各卡各端口的 TX 和 RX。每轮取活跃卡公共时间段，首尾各去掉 25 ms，每个端口每轮至少保留 3 个采样点。`a0_ub_GB_s` 汇总 A0 对应方向各端口平均带宽，`f_ub_GB_s` 汇总各 F 另一端的带宽。msprof 的 MB/s 按 1,000 换算为 GB/s。已知 A0 单向总带宽时传入 `--peak-gb-s` 计算占用率，未知时百分比留空。
- **比较相同方向和卡组。** 若逐行通信带宽低于连续通信，优先检查请求粒度和队列开销。若逐行通信明显快于 `fanout`，需结合 FFN 打点核对计算和通信之间的等待。判断物理链路是否饱和还需要核实端口覆盖和单向峰值。

## 单 A 来源的 F 卡并发对照

固定 4A4F、EP4、单槽和相同的随机输入，只让 A0 发布。`--active-f 1 2 4` 控制同时执行的 F 卡数。每次发布后四张 F 各执行一次，分四轮、两轮或一轮完成。双卡轮换三种配对，A0 在全部回写完成后统一接收。每轮计时只覆盖同组的 FFN。保持八卡可用，测试期间避免其他进程使用这些卡。

`--rows` 默认为 16384，对应 MBT 32K 前 20 层单个满载 ubatch 的行数。每张 F 固定处理 24576 条路由，96 个专家各 256 行。使用本版 `build_sweep.sh` 生成的 `BS_BUILD`。以下先复现已有 profiling 的传输配置。

```bash
BS_BUILD=/path/from/build_sweep BS_MODES=fanout \
AFD_DG_DISPATCH_TRANSPORT=mte AFD_DG_COMBINE_TRANSPORT=urma \
AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=1 \
bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384 --active-f 1 2 4
```

各档交替运行。每次检查四张 F 的回执，最后一次检查 A0 完整输出与预热结果的哈希一致。用主机时间和设备 Event 估算 FFN 的公共执行区间下界。若下发晚于预置延时，或并发组的公共区间不足最短 FFN 时长的 80%，丢弃整次发布。此规则只检查 FFN 并发，不能保证每次拉取指令同时发出。

结果自动写入 `RUN_DIR/stats/fanout.csv`。`valid` 和 `rejected` 按 A0 发布次数统计。`mean_f_ms` 是各 F 的平均耗时，`mean_wave_ms` 是每组最慢 F 的耗时取平均。`input_equiv_GB_s` 以并发组总路由数乘每行 5280 字节再除以 `mean_wave_ms` 换算，包含计算与回写的影响。`fanout` 默认打开 FFN 打点，另存分卡 `ffn_pipeline.csv`。关闭打点可复核吞吐。

若增大并发后 `input_equiv_GB_s` 趋平，且 `dispatch_wait_pct` 和每块拉取耗时上升，说明多个 F 访问同一个 A 时出现争用。对照回写耗时和写 CQ 未就绪次数判断反向影响。物理出口利用率需另采 A0 发送方向链路计数。原始归档可用 `python3 csrc/npu/deep_gemm/fanout_report.py "$RUN_DIR/fanout.zip" --out stats` 重新汇总。

## 对比 Dispatch 和 Combine 的四种传输组合

先用本版本的 `build_sweep.sh` 完整重建一次。把下方命令中的路径替换为它输出的 `BS_BUILD`。固定来源读取顺序和输入规模，四组各自运行 EP4 精度参考。第一次启动新传输模式会在计时前预编译对应的 FFN。

```bash
(
    set -euo pipefail
    export BS_BUILD=/path/from/build_sweep
    export BS_MODES="ep4 cp4 cp2 cp1" AFD_DG_SOURCE_ORDER=contiguous
    dg=csrc/npu/deep_gemm
    for dispatch in mte urma; do
        export AFD_DG_DISPATCH_TRANSPORT="$dispatch"
        for transport in mte urma; do
            log=$(mktemp)
            AFD_DG_COMBINE_TRANSPORT="$transport" bash "$dg/sweep_bs.sh" \
                --rows 128 4096 16384 32768 65536 | tee "$log"
            run=$(sed -n 's/^SWEEP_DONE //p' "$log")
            python3 "$dg/sweep_report.py" "$run/raw.zip" --out "$run/stats"
        done
    done
)
```

比较 `stats/claims.csv` 同一 `mode`、`rows_per_A` 下的 `mean_F_ms_per_claim` 和 `stable`。回写包含在 F 侧 FFN 内，A 侧 `recv_ms` 测的是接收与归约，不能单独代表 URMA 传输时间。原始 JSON 和 CSV 记录 `dispatch_transport` 和 `combine_transport`，历史异步数据默认为 `mte`。不同传输或读取顺序的异步归档分开汇总。

### 同步 EP8 基线

重建 `BS_BUILD` 后设置 `NATIVE_DG_COMBINE_TRANSPORT=urma`，仅 EP8 切到仓内同步 URMA，EP4 始终使用镜像 MTE 核对输出。默认值 `mte` 保留镜像 EP8。该参数与异步 F 侧的 `AFD_DG_COMBINE_TRANSPORT` 相互独立。

```bash
(
    set -euo pipefail
    export BS_BUILD=/path/from/build_sweep BS_MODES="ep4 ep8"
    dg=csrc/npu/deep_gemm
    for backend in mte urma; do
        log=$(mktemp)
        NATIVE_DG_COMBINE_TRANSPORT=$backend bash "$dg/sweep_bs.sh" \
            --rows 512 16384 | tee "$log"
        run=$(sed -n 's/^SWEEP_DONE //p' "$log")
        python3 "$dg/sweep_report.py" "$run/raw.zip" --out "$run/stats"
    done
)
```

512 和 16384 对应 Native 16K MBT、四条 4K 请求的后段和前段行数。合成测试为 384 个专家，端到端 Native 另有 32 个冗余专家。分开汇总两次 EP8 的 `summary.csv`，按 `combine_transport` 比较。与异步结果配对时，`comparisons.csv` 用 `baseline_transport` 标注同步传输方式。

## 对比 F 侧连续和跨卡交错读取

FFN 内核新增启动参数，先用上面的 `build_sweep.sh` 重新生成一次 `BS_BUILD`。两个模式复用同一构建。以下命令在容器内执行，EP4 参考只生成一次，两次单独汇总，各自验证输入、权重、输出和回执。

```bash
(
    set -euo pipefail
    export BS_BUILD=/path/from/build_sweep
    dg=csrc/npu/deep_gemm
    for order in native contiguous interleaved; do
        if [[ $order == native ]]; then
            export BS_MODES=ep4 AFD_DG_SOURCE_ORDER=contiguous
        else
            export BS_MODES="cp4 cp2 cp1" AFD_DG_SOURCE_ORDER="$order"
        fi
        log=$(mktemp)
        bash "$dg/sweep_bs.sh" --rows 128 4096 16384 65536 | tee "$log"
        run=$(sed -n 's/^SWEEP_DONE //p' "$log")
        if [[ $order == native ]]; then
            ref="$run/raw.zip"
        else
            python3 "$dg/sweep_report.py" "$ref" "$run/raw.zip" --out "$run/stats"
        fi
    done
)
```

比较两份 `stats/claims.csv` 中相同 `mode` 和 `rows_per_A` 的 `mean_F_ms_per_claim`，结合 `stable` 检查波动。CP4、CP2 能跨卡交错，静态 CP1 作为单来源对照。`summary.csv` 还可观察 Send、Recv 和总卡时。原始 JSON 和 CSV 记录 `source_order`。历史归档按连续访问处理。不同顺序的异步结果须分别汇总，避免混算。此测试测量整个 FFN，无法单独给出链路带宽。

## FFN 流水打点

`AFD_DG_FFN_PROFILE` 控制拆分 FFN 的 JIT 内核。`0` 关闭，`1` 记录每次领取的汇总，`2` 追加代码段耗时和逐组回写记录。普通测试默认 `0`，`fanout` 默认 `1`。每个 rank 取相同值。更新后重新执行一次 `build_sweep.sh`，三个档位共用新的 `BS_BUILD`。四种传输组合均可使用。打点不改变通信窗口、回执和在途上限，正式吞吐用 `0`。

### 查看每组回写

下面固定 A0 作为唯一来源，在相同负载下对照一组和两组在途。每轮自动生成 `RUN_DIR/stats/` 下的报告。

```bash
(
    set -e
    export BS_BUILD=/path/from/build_sweep BS_MODES=fanout
    export AFD_DG_FFN_PROFILE=2 AFD_DG_SOURCE_ORDER=interleaved
    export AFD_DG_DISPATCH_TRANSPORT=mte AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_DISPATCH_ROWS_PER_STEP=2 AFD_DG_COMBINE_ROWS_PER_STEP=2
    for groups in 1 2; do
        export AFD_DG_COMBINE_INFLIGHT_GROUPS="$groups"
        bash csrc/npu/deep_gemm/sweep_bs.sh --rows 16384 --active-f 1 2 4
    done
)
```

- 先看 `ffn_group_summary.csv`。同一张 F、同一 `active_f` 下，比较首组 `first`、中间组 `middle`、末组 `last`。只有一组的任务单列 `only`。`groups` 是组数，`mean_wait_cycles` 是每组从末块投递到看到回执的平均周期。尾组可不足 16 块，先核对 `mean_group_blocks`。
- 再看 `ffn_groups.csv.gz`。每行对应这张 F 上与 AIC0 配对的 AIV1 的一个 Combine 组。用运行编号 `run`、形状、F、领取序号 `step` 和组号 `group` 对齐。保留 `layer`、`source_mask` 和末组实际块数。`ffn_pipeline.csv` 同时给出各代码段耗时。
- 普通 sweep 同时包含 `ep4` 和 `cp1/2/4` 中任一模式时，`2` 档也会自动出报告。分次运行可按下文用 `sweep_report.py` 传入一份 ep4 参考和同档位的拆分归档。`measure_ready.sh` 的两份附加表随 `ready_metrics.zip` 打包。

#### 投递到回执期间 AIV1 在做什么

同一核、同一次领取，以 AIV1 主循环开始为零点。每 16 个 M 块或最后不足 16 块形成一组。记录原有投递和轮询路径，无额外 CQ 查询或同步指令。

| 逐组字段（单位为周期） | 采样点 |
| --- | --- |
| `first_post_cycles`、`post_cycles` | 本组首块、末块回写代码段结束。URMA 含提交和原有 DSB。`post_span_cycles` 包括中间穿插的其他工作 |
| `first_probe_cycles`、`last_miss_cycles` | 本组成为队首后第一次查写 CQ、最后一次查空。一次命中时后者为空 |
| `observed_cycles`、`published_cycles` | 查到本组完成、本核发布 Combine 进度。其他核的收尾另见 `drain_cycles` |
| `wait_cycles` | `observed - post`。含排在早先组后面的时间、其他工作和检查。MTE 没有写 CQ，保留投递点，省略 CQ 统计 |
| `to_first_probe_cycles`、`observation_gap_cycles` | 投递到第一次查、最后查空到查到回执。首次即命中时第二项从投递算起。间隔大时，回执可能早已到达，实际到达时刻不可见 |

对每组在投递和看到回执时取累计计数之差。以下六项相加为 `wait_cycles`。汇总表中各项 `_pct` 用同一分组内该项总周期除以总 `wait_cycles`。

| 字段（省略 `_cycles`） | 归类 |
| --- | --- |
| `activation` / `linear2` | 执行 SwiGLU、量化和写回的分支（含等输入和 FIX） / 确认 Linear2 写完、归还 FIX 资源的分支 |
| `dispatch_progress` / `push_issue` | 推进 Dispatch 的调用（含处理读回执） / 为后续组准备或投递回写 |
| `idle` / `other` | 三条路径均未推进的轮次 / 剩余时间，包括其他检查、进度发布、循环和打点开销 |

下面几项已包含在上述六项中，不能重复相加。

- `idle` 期间硬件仍可搬运。`drain_only` 是其中本核已完成后处理、拉取和全部回写投递，仅剩写 CQ 的部分。`full_idle` 是仍有块要发、写窗口已满且整轮都没有进展的部分。窗口满时下一块也可能尚未就绪。
- `activation_input` 统计激活分支读取路由权重和等输入的代码段，`linear2_fix` 统计等待 Linear2 写完的代码段。两者分别包含在 `activation` 和 `linear2` 中。
- `push_poll` 是调用写 CQ 轮询的累计开销，可与 `idle` 重叠。

`cq_misses` 和 `write_window_full` 统计区间内队首查询，可能涉及更早投递的组。多组在途时，同一段工作可落入多个组的区间。按任务看 `ffn_pipeline.csv` 的 `cq_pending_cycles`，该列对同一次领取的区间求并集后再取均值。

#### Dispatch 和 Combine 内部

以下是 `ffn_pipeline.csv` 中每次有效领取的平均累计周期，字段带 `_cycles` 后缀。只测 Scalar 执行这些代码段的跨度，包括发指令和局部等待。异步引擎可继续运行，不能直接据此换算物理带宽。

| 路径 | 代码段 |
| --- | --- |
| 就绪检查 | `pull_check` 检查输入环能否复用，`pull_prefix` 定位专家和来源前缀，`push_check` 检查是否还有块且结果就绪 |
| 通用 | `pull_route`、`push_route` 计算行地址和路由，`pull_metadata` 保存路由权重和回写位置 |
| MTE Dispatch | `pull_reuse` 等 UB 槽复用，`pull_load` 发起数据和 scale 拉取，`pull_full` 等 MTE2，`pull_store` 发起本地写入 |
| MTE Combine | `push_load` 读本地结果，`push_store` 写回 A，`push_load_lock` 和 `push_store_lock` 单列获取流水锁前后的准备与加锁耗时 |
| URMA | `pull_read` / `push_write` 构造读写请求。`pull_` / `push_` 后接 `flush`、`credit`、`commit`、`barrier`、`poll` 依次记录冲刷提交队列、取回可用槽、敲门铃、原有 DSB 和查 CQ |
| 就绪发布 | `pull_publish` / `push_publish` 发布本核进度，URMA 包括命中后的 DSB |

### 对照不同来源数

固定每张 F 每次处理 24576 条路由，比较 CP1 的 16384 行、CP2 的 8192 行和 CP4 的 4096 行。另测每 A 512 行，对应端到端 MBT 32768、每请求 4096 行、两等分微批时后 20 层的单槽大小。

```bash
(
    set -euo pipefail
    export BS_BUILD=/path/from/build_sweep
    export BS_MODES="ep4 cp1 cp2 cp4" AFD_DG_FFN_PROFILE=1
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_COMBINE_TRANSPORT=mte
    dg=csrc/npu/deep_gemm
    log=$(mktemp)
    bash "$dg/sweep_bs.sh" --rows 512 4096 8192 16384 | tee "$log"
    run=$(sed -n 's/^SWEEP_DONE //p' "$log")
    python3 "$dg/sweep_report.py" "$run/raw.zip" --out "$run/stats"
)
```

`raw.zip` 保留各 F 的原始记录，`stats/ffn_pipeline.csv` 按模式、行数和 F 分组，和外层 Event 统计排除同一批迟交样本。按 `mode` 和 `rows_per_A` 关联 `claims.csv`。分开汇总打点与未打点归档。历史归档视为关闭。另可在常规 4K 构建上执行 `AFD_DG_FFN_PROFILE=1 bash csrc/npu/deep_gemm/measure_ready.sh`，对照 CP4 连续执行和上游已完成两种情况。结果在 `ready_metrics.zip` 内，`mode` 为 continuous 或外部延迟 ticks。

### 指标口径

每张 F 每次有效领取为一个样本。记录第 0 个 AIC 和对应的 AIV0、AIV1。字段顺序见 [ffn_profile.py](ffn_profile.py)。时长来自 `asc_get_system_cycle()` 的同核差值，保留原始周期。各列默认取样本均值，P50/P95 为升序最近秩。不同核的时间会重叠，不可相加。轮询包含检查本身的成本，新增读时钟、检查和写记录也会扰动流水。

| 字段 | 含义 |
| --- | --- |
| `width` / `sources` | 参与的物理槽数 / 去重后的 A 卡数。双槽同卡算一个来源 |
| `claim_wait_cycles` / `setup_cycles` | 从开始寻找任务到发现首个就绪组 / 随后归并、建专家前缀和写回执的时间。整次空闲返回和关闭排除 |
| `dispatch_wait_pct` | AIC 检查和等待激活就绪的累计周期除以 AIC 主循环累计周期 |
| `linear1_wait_pct` / `ring_wait_pct` | 同一分母，分别为等第一轮计算后处理完成、等旧输出回写后复用环形缓冲区 |
| `aic_cycles` / `join_cycles` / `weights_cycles` | AIC 主循环含上述等待、结束时核间同步、AIV0 权重流水跨度（含等待下游） |
| `pull_issue_cycles` / `push_issue_cycles` | AIV1 累计拉取和回写代码段用时，含发指令和局部等待。URMA 拉取和回写含投递，CQ 轮询单列 |
| `pull_begin/end`、`push_begin/end` 对应的 `_cycles` 列 | 相对 AIV1 循环起点的首次和末次发起区间边界。`overlap_window_cycles` 取两区间交集长度，含间隙，不能当作 DMA 同时忙碌的周期 |
| `aiv_cycles` / `drain_cycles` / `push_tail_cycles` | AIV1 循环跨度、循环后等全部核回写完成、最后一次本核回写代码段结束至全核确认的总尾部 |
| `mean_read_cq_misses` | URMA 拉取完成记录未到的轮询次数。用 `dispatch_wait_pct` 与 F 执行时间判断收益，次数仅作辅助 |
| `mean_pull_ring_misses` / `mean_output_misses` / `mean_cq_misses` | 输入环未释放、Linear2 输出未到、URMA 写 CQ 未到的检查次数，结合 `mean_polls` 看。检查失败时仍可推进其他工作 |
| `mean_peak_write_groups` | 每次 F 领取任务期间，采样核已提交完成标记且尚未收到回执的最大组数，按领取次数取均值 |
| `mean_write_window_full` | 写 CQ 轮询未命中且在途组数已满、还有块要发的次数，按领取次数取均值。排除最终排空，次数不代表等待时长 |
| `other_start_pct` / `other_half_pct` / `other_end_pct` | 当前领取组之外的 A 卡有未领取槽的样本占比。分别在 AIV1 循环前、本核拉取过半 M 块、回写确认后采样，允许不同层。无 M 块时中点记零 |

`new_other_half_pct` 是拉取过半时已有其他 A 卡就绪、且该卡在本次循环开始时没有待取任务的样本占比。单算子分阶段测试在 FFN 前已经提交全部输入。跨任务预取的机会要看端到端数据。计数器不直接测量链路带宽或 MTE 空闲率。

## 计时与校验

1. 无内核打点。每个异步阶段使用主机 Store 等待所有上游卡的完成事件。先双 Send，再每个 F 连续执行两份所需的全部 FFN，最后双 Recv。各阶段分别延迟约 2 或 6 ms，外部 NPU Event 仅覆盖其后的算子。F 每个计时间隔含连续的 4/CP 次调用，按两份合计统计，并不假设领取顺序。同步版本也用相同延迟后连续两次调用，另保留完全无延迟的连续运行对照。
2. 每个形状默认预热 3 对，然后 3 轮，每轮 12 对，T 大于 16384 时每轮 6 对。轮内交替使用两档延迟，逐轮互换起始延迟。每个阶段都检查提交结束时间，若任一卡未在设备延迟窗口内完成提交，则整对排除并保留原样本。用同一台主机的单调时钟复核每个阶段均在前一阶段全部设备确认完成后才提交。
3. 异步卡时为 4 张 A 的 Send、Recv 和 4 张 F 的全部 FFN 事件时长之和。同步卡时为所有参与卡的完整 MegaMoE 事件时长之和。除以对应两份的全部路由数，单位为卡·ns/路由。数字越小越好。倒数乘 10 亿为按计时区间折算的路由数/(卡·秒)。该值会包含算子内部同步，不含人为延迟、阶段间空闲以及其它角色的空转，不能当作机器常驻八卡的实际吞吐。
4. 核对输入和打包权重摘要、原版逐专家计数、异步首尾两次诊断的全部队列号和路由数。每份输出比较最多 512 行 BF16 的全部通道，覆盖末行。检查限定为诊断和复测样本，计时阶段关闭回执。独立的同步连续数据方便判断延迟对原始同步基线的影响。
5. `summary.csv` 包含每配置总卡时、分阶段时长、两档延迟均值、逐轮均值极差相对均值、P50/P95。分位数基于每对的全卡归一化成本。每轮至少保留四对，缺失时停止汇总。轮间均值极差或两档均值之差超过总均值约 5%，或排除超过 10% 的样本时标为需复测。跨配置相差一个数量级时另提示。详见 `rounds.csv`、`pairs.csv`、`comparisons.csv`。

## 2026-12-23 八卡实测

测试构建 `cc765500`，运行脚本 `d51fb238`，构建目录 `build/bs.pV6iGepl`。首轮作业 `45ad1addc53e7d834a103521b74e0abb` 生成 `build/sweep.3ttpByz9/raw.zip`，默认 3 轮。复测作业 `ab891910c5983445805fecf015ada336` 生成 `build/sweep.w4ShYiFN/raw.zip`。复测使用 `BS_MODES="ep8 cp4 cp2"`，选项为 `--rows 65536 32768 16384 8192 4096 1024 --rounds 5 --pairs 24 --warmup 5`。下表合并初测与复测的全部有效样本，每份贡献相同权重。

单位为卡·ns/路由。T 是每个输入 rank 的 token 数。同步组同样在外部延迟后计时，每个算子内部等待保留。

| T | 同步 EP4 | 同步 EP8 | 异步 CP4 | 异步 CP2 | 异步 CP1 |
|---:|---:|---:|---:|---:|---:|
|128|1437.70|764.00|960.60|1806.93|3493.21|
|256|725.63|385.38|501.27|924.76|1768.40|
|512|368.77|199.17|265.27|477.06|899.59|
|1024|190.84|110.06|147.52|252.43|467.34|
|2048|133.85|102.63|117.18|172.53|320.90|
|4096|134.00|101.88|114.11|160.81|301.43|
|8192|136.28|106.08*|114.32|160.62|288.51|
|16384|142.14|109.18|119.79|166.39|287.13|
|32768|137.04|111.27|154.47|188.10|294.79|
|65536|139.11|112.46|129.90|219.93|305.10|

- 两次作业共 3420 对，未排除样本，异步 2172 对的全部阶段顺序正确。校验 1408 条 F 回执。输出抽样、输入及对应权重的摘要均匹配。异步 30 个点最大轮间极差 4.10%，两档延迟均值最大差异 1.09%。星号为同步 EP8 的 8192 行，初测均值 104.23，五轮复测均值 106.64 且极差 0.77%，合并后八轮极差仍为 7.33%。
- CP4 最低卡时在 T=4096，每条路由的 Send、FFN、Recv 分别约 8.22、88.45、17.44 卡·ns。同 T 下比同步 EP4 节省 14.84%，比同步 EP8 多 12.00%。若固定为总共 16384 个输入 token，同步 EP8 对应 T=2048，成本为 102.63，CP4 多 11.18%。
- 同步 EP8 的连续对照对运行条件更敏感。T=4096 的连续对照为 109.90 卡·ns，八轮极差 13.65%。不要把延迟口径的优势外推为端到端吞吐。CP4 在 32K 的 FFN 成本回升两次均出现，成本从 16K 的 94.46 上升至 129.54 卡·ns/路由，64K 又降至 105.78。单次 FFN 时间仍随行数增加。
- `claims.csv` 按每次逻辑任务的合并行数排序。F 的单次时间取这一批所需的全部 FFN 时长除以调用次数。每个 F 每次同样处理 24576 条路由、96 个专家各 256 行时，CP4、CP2、CP1 对应 T=4096、8192、16384，每次 FFN 分别为 2.174、3.323、6.434 ms。来源数变化也改变了数据读写的并发关系。该现象值得进一步验证，尚不能将耗时差直接归因于互联带宽。

在服务器的仓库根目录复算。

```bash
D=csrc/npu/deep_gemm
python3 -B "$D/sweep_report.py" "$D/build/sweep.3ttpByz9/raw.zip" \
    "$D/build/sweep.w4ShYiFN/raw.zip" --out "$D/build/sweep.3ttpByz9/stats"
```
