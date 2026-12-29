# A5 同步 MegaMoE 基线

本目录提供独立的 `afd_deep_gemm` 模块，供同步基线与拆分异步算子对照。它使用本目录下的 C++ 扩展、设备头文件和 Ascend JIT。[VA035 端到端实验](../../../recipe/npu/va035/README.md) 使用此模块的异步三算子，镜像中的 `deep_gemm` 继续提供 mHC 与 Gate。

异步三算子的编译方式与验证边界见 [ASYNC.md](ASYNC.md)。同步版提前归约的对照实验见 [REDUCTION_ABC.md](REDUCTION_ABC.md)。

## Combine 无损压缩

`AFD_DG_COMBINE_COMPRESS=1` 让 MegaFFN 对每槽至少 4,096 个 token 的路由结果逐行尝试无损编码。压缩成功时每行从 10,240 B 降为 7,808 B，其余行按 BF16 原样发送。A.Recv 解码后再规约。默认关闭，可与提前规约、分桶及 MTE 或 URMA 回写组合使用。更新后重建扩展，所有 rank 统一设置开关，或向 `precompile_async` 和 `AsyncMegaBuffer` 传入 `combine_compress=True`。

详见[回写协议与额外访存](ASYNC.md#combine-无损压缩)、[单算子对照](SWEEP.md#combine-无损压缩)和[端到端对照](../../../recipe/npu/va035/README.md#combine-无损压缩)。

## A 侧提前规约

`AFD_DG_EARLY_REDUCE=1` 让 A.Recv 在共享专家计算期间先规约已到齐的 token。AIC 继续做共享专家矩阵乘，AIV1 负责激活、量化和确认输出写完，AIV0 同时规约较早完成的行。共享专家算完后，两个 AIV 分担余下的行。此优化减少末尾集中规约的工作量。F 依然逐条回传路由结果，BF16 回传字节数不变。

开关默认 `0`，支持 MTE 和 URMA。所有 rank 使用相同的设置。更新后重新构建一次，之后可在进程启动前切换，也可向 `precompile_async` 和 `AsyncMegaBuffer` 传入 `early_reduce=True`。详见[进度与槽复用](ASYNC.md#a-侧提前规约)、[单算子对照](SWEEP.md#a-侧提前规约)和[端到端对照](../../../recipe/npu/va035/README.md#a-侧提前规约)。

## A 侧路由分桶

`AFD_DG_SEND_BUCKET=1` 让 A.Send 在单槽实际输入达到 5120 个 token 时按专家分桶。默认值为 `0`。关闭开关或输入低于门限时，每个 AIV 仍遍历完整的 TopK 表，只处理分给自己的 6 个专家。

开启后，64 个 AIV 各读一段完整 token 的 TopK 表。每个核先统计自己这段中每个专家的路由数，再由各核分工计算每个专家在各段的写入起点。每个核按专家整理本段路由，直接写入对应 F 的路由表。这样每条 TopK 记录只需从 A 的输入表读取一次，代价是两次 A 卡内核间同步。计数和偏移临时借用当前槽在发布前空闲的 Combine 回写区，不增加通信窗口。

分桶改变路由表的生成方式，保留每条路由的原始 TopK 位置、权重和掩码。Dispatch 与 Combine 可分别使用 MTE 或 URMA。叠加 `AFD_DG_DISPATCH_DEDUP=1` 时，同一 token 的 6 个位置由同一个核检查，每个重复命中的目标 F 只登记一次。每 4 个核分段写入同一份清单，F 仍按每个来源槽 16 份清单读取。

重建一次后，所有 rank 在启动前设置相同的开关，也可以向 `precompile_async` 和 `AsyncMegaBuffer` 同时传入 `send_bucket=True`。切换只改变 A.Send 的 JIT 版本。分桶实现改自 [A5 交接补丁](https://github.com/lqy16/afd-urma-a5-handoff/pull/1)。参见[单算子对照](SWEEP.md#a-侧路由分桶)和[端到端对照](../../../recipe/npu/va035/README.md#a-侧路由分桶)。

## Dispatch 输入去重

`AFD_DG_DISPATCH_DEDUP=0`（默认）按路由拉取。设为 `1` 后，若一个 token 命中 F0 的三个专家和 F1 的一个专家，F0 只跨卡读取一次 FP8 输入和 scale，F1 仍读取一次。四条路由各自保留权重、计算行和回写位置。不同 A 卡、不同槽或不同批次的相同行号互相独立。

A 在生成路由表时标记同一 F 上的重复输入。原路径由命中该 F 的第一个有效 TopK 位置负责登记，分桶路径由持有该 token 全部 TopK 位置的核统一登记。F 只预取这些重复输入，使用原工作区的空闲范围存放清单和缓存。MTE 等写入完成，URMA 等 READ 回执，随后本卡 32 个 AIV1 同步一次。命中缓存的路由用本地 MTE 搬入专家输入环，单次命中的路由仍按所选传输方式直接拉取。没有重复输入时跳过同步。归并仍只选已经就绪的任务。

开启 `interleaved` 时，各 AIV1 从不同的归并成员开始预取，之后按原有的专家行交错顺序展开。重建主机扩展后可在进程启动前设置环境变量，或给 `precompile_async` 和 `AsyncMegaBuffer` 显式传入 `dispatch_dedup=True`。所有 rank 须一致，切换后 Send 和 FFN 使用各自的 JIT 缓存项。

代价包括 A 侧检查与清单写入、F 侧首块前的预取和本地展开。通信窗口大小、队列数和 Combine 保持原样。用[单算子对照](SWEEP.md#dispatch-输入去重)核对少读的行数，再看[端到端吞吐](../../../recipe/npu/va035/README.md#dispatch-输入去重)。

## URMA Dispatch 与 Combine

两个方向各选 `mte`（默认）或 `urma`。默认路径由同一个 AIV1 轮流下发拉取和回写，两边有各自的 UB 缓冲，都用 MTE2 读、MTE3 写。每个方向使用交换网络 URMA 时，主端点为该方向建立 32 条独立队列。

每张 F 的 32 个 AIV1 各自处理固定的行，每个核都做读取和回写。见[单算子实验](SWEEP.md#urma-三路分流与-mte-双路配置)。

- `AFD_DG_DISPATCH_TRANSPORT` 为全部读核选择 `mte` 或 `urma`。`AFD_DG_DISPATCH_MESH_AIVS=auto` 保留原选路。显式填 0–32 后，MTE 在两个核域平分主路核数，奇数时第一个域多分一个。设 16 时，0–7、16–23 号核走单路径，其余走多路径。URMA 先分配 Mesh 读核，再分配 `AFD_DG_DISPATCH_P1_AIVS` 个 P1 读核，剩余走 P2。
- MTE 双路沿用 [lqy16 的成对建联方案](https://github.com/lqy16/afd-urma-a5-handoff/blob/55dc4a62844cb06087df28e79f449710cbcbe5ae/docs/megaffn-optimizations/mte.md)。每个 rank 注册一次窗口，在同一次 `HcclChannelAcquire` 提交 7 个主描述符和 4 个跨角色备用描述符。同一对描述符共用第 1 层 UB_MEM 端点、内存句柄和标签。F 侧 `pathMode` 依次为 1、2，A 侧为 1、1。两条通道句柄必须不同，F 侧两个远端地址必须不同且非空。
- 控制消息始终走主地址。双路 MTE 读写时，每个核沿同一映射拉取并回写。切换到 URMA Combine 后，回写独立选平面。MTE 多路径采用硬件选路，实际 Mesh、P1、P2 流量见[物理端口验证](SWEEP.md#物理端口验证)。
- URMA 在每对 A–F 的直连端点上单独建队列。四轮配对覆盖全部 16 对，每对的队列数为 Mesh 读核数加写核数，两个方向分别使用独立的提交和完成队列。每个核按物理 A 选择队列，同一张 A 的两个槽共用队列并通过偏移区分。P1、P2 的队列都能访问多个 A。
- `AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_COMBINE_P1_AIVS=8` 让编号 3、7、…、31 的 AIV1 走两口平面 P1，其余 24 个走 P2。设置 `AFD_DG_COMBINE_MESH_AIVS` 后，前 N 核写 Mesh，再从余下的核中均匀选择 P1 写核。每个核使用所选平面的队列、远端地址和访问凭据。读队列始终独立，写入完成后仍按原协议发布进度。

`AFD_DG_DISPATCH_TRANSPORT=urma` 时，未缓存的行按原路由读取 A 槽。每行用两条 URMA READ 分别将 FP8 输入和 MX scale 直接搬到 F 本地 GM 输入环。每个 AIV1 对该 M 块用到的每条队列各提交一个带 fence 的 NOP，最多挂起 4 块。按块记录尚未回执的队列，全部完成后该核只贡献一次 `kDispatched`，无行可搬的核直接贡献。AIC 等该块所有核就绪后执行 Linear1。此流水仅覆盖已领取任务，未跨任务预取。A 侧发布、路由元数据和输入环复用条件不变。

`AFD_DG_COMBINE_TRANSPORT=mte` 保留原有 F 到 A 的 BF16 行回写。设置为 `urma` 后，F 卡的 AIV1 把本地输出环中每行的 GM 地址和目标偏移写成 URMA WRITE 描述符，交给 HCOMM 的 UBC_CTP 通道传输。目标偏移由 A 的槽号、Combine 缓冲区偏移和原始 token/TopK 行号计算。共享专家、归约和完成标志继续走原路径。两种模式都可以独立搭配 `AFD_DG_SOURCE_ORDER`。

- 任一方向开启 URMA 时，八个端点在原有对称区上额外注册 URMA 内存。无需再分配一份专家输出，通信队列本身会占用额外资源。
- 回写时每个 M 块提交一次描述符。每 16 个 M 块以及最后一组，用带 fence 的 NOP 确认先前的 WRITE 已完成。Mesh 回写对该组涉及的每张 A 各发一个 NOP，即使最后一块只写一张 A，也要等全组的目标卡全部回执。等完成记录期间，AIV1 仍可推进输入读取和激活计算。本核在该组无数据且此前的回写已全部确认时可直接报告完成。
- `AFD_DG_COMBINE_INFLIGHT_GROUPS` 控制每个 AIV1 的在途回写组数。默认 1，设为 2 或 3 时可以在等待前一组回执期间继续发下一组。每次按序确认一组，只释放这一组的输出地址。详见[在途组数实验](SWEEP.md#调整-urma-combine-在途组数)。
- 确认后发布 `kCombineSent`，允许 AIC 复用本地输出环。全部核完成最后一组后再向对应的 A 槽写 `done`。通道建立失败、完成记录报错或超时均按失败处理，不自动切回 MTE。

队列实现来自 [DeepGEMM-Ascend fd5d22d 的 comm/urma.hpp](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/comm/urma.hpp)，沿用目录内 MIT 许可。本分支新增异步 FFN 接入和完成错误检查。见[单算子对照](SWEEP.md)和[端到端对照](../../../recipe/npu/va035/README.md#urma-dispatch-与-combine-对照)。

同步 EP8 通过 `NATIVE_DG_COMBINE_TRANSPORT=urma` 启用仓内基线。每个 AIV1 保留两个本卡回写缓冲区，将第三个用作 URMA 队列状态和描述符空间，保持提前归约的 UB 布局。远端地址按目标卡的 `combine_input` 和原始行号计算。写完成后沿用同步 DG 的进度前缀通知各卡归约。端到端与单算子分别使用各自的构建目录。默认 MTE 仍调用原镜像。

## FFN 流水诊断

运行时设置 `AFD_DG_FFN_PROFILE=1` 可记录 F 侧输入等待、输出环复用等待、拉取与回写进度，以及其他 A 卡的就绪情况。默认关闭。见[单算子实验与指标口径](SWEEP.md#ffn-流水打点)和[端到端实验](../../../recipe/npu/va035/README.md#ffn-流水打点)。

## VA035 同层归并

[异步单算子](ASYNC.md)的固定分组和单条回执适用于默认独立构建。VA035 离线构建在 CP1 下启用动态归并，CP2/CP4 保持静态分组。详见[运行及对照方法](../../../recipe/npu/va035/README.md#同层归并对照)。

每张 F 先按轮转顺序选取一个就绪槽，再扫描其余物理槽一次，只合并相同权重层的已发布任务。下一次从首个槽的后继开始，避免持续跳过其他层。每个槽独立检查代号。归并时按专家累加各来源行数，未使用列重复末尾的累积值。输入地址和回写地址都由来源的 A rank 和槽号确定。每个来源完成后收到自己的原始票据。

VA035 构建通过 `AFD_MAX_MBT` 确定单槽行数，按 8 个来源固定 CP1 工作区和回执布局。运行时 `AFD_MBT` 指定每个 A 的调度预算。`AFD_DG_MERGE_LIMIT` 默认 4，允许 1 到 8 的整数。FFN 启动时将上限作为内核参数传给 `claim`，达到上限就结束扫描。切换这两个运行参数可复用构建和 JIT 缓存。

`AFD_DG_SOURCE_ORDER` 控制 F 拉取路由输入的顺序。默认 `contiguous` 沿用各来源按槽拼接的行号。`interleaved` 沿用 Native DG 的跨卡交错算法。每个专家独立统计总行数 M 和有数据的 A 卡数 R，同卡两个槽只计一次。取不小于 `ceil(M/R)` 且与 M 互质的最小步长 S，第 i 个计算行读取拼接后的第 `(i*S) % M` 行。仅有一张来源卡时保持连续。互质保证一个专家的每行恰好读取一次。

例如四张卡各贡献 64 行，M=256、S=65。前四个计算行分别读 A0 的第 0 行、A1 的第 1 行、A2 的第 2 行和 A3 的第 3 行。各来源不均衡时不保证严格轮转。归并成员、计算行数、通信方式和回执保持不变。每行携带对应的路由权重和原始回写地址，无需在 Combine 再做一次置换。连续访问有利于顺序读取 F 本地路由表，但表项中的 token 编号由路由决定，A 上的激活地址仍可能跳跃。交错访问把相邻计算行的请求分散到多张卡，每行 5120 字节的 FP8 激活仍连续读取。单算子对照见 [SWEEP.md](SWEEP.md)。

每次领取的回执为连续的 `int32[8, 5]`。每行记录原始代号、物理槽、层、行数和本 F 的路由数。有效记录紧密排列，其后补零。首行代号为零时，槽号 -1 表示空闲，非负值表示关闭。框架在排空后统一解析回执。

## 来源与范围

- AFD 基线为 `feat/va035-dsv41-a5` 的 `6e5ddcd7d62b8bd5c864d9c73042d775cf9aa1eb`。
- DeepGEMM-Ascend 为 `fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7`，与目标镜像中的 0.1.6+gfd5d22d 对应。保留 [MIT 许可](LICENSE)。
- DeepJIT 为其子模块 `18fe520b0473fc45d32d2f0e86923da707de19ab`，保留 [MIT 许可](third-party/deep-jit/LICENSE)。只引入 Ascend 后端、编译、缓存、装载与执行所需的头文件。
- 以 `csrc/apis/mega_moe.hpp`、DeepJIT 的 `python_api.hpp` 和动态生成代码引用的 `deep_gemm/mega_moe.hpp` 为依赖入口。保留 HCCL 对称缓冲区与 URMA 通道。同步内核 `mega_moe.hpp` 增加了可选 URMA 回写。Python 的 `mega/inference.py` 保持上游接口。独立 GEMM、Gate、mHC、注意力、CUDA 和上游测试框架不在范围内。
- 主机侧改动包括独立模块名、局部 pybind 类型、GCC 12 下使用 Torch 自带的 fmt、可选的 libdwfl 符号解析、显式引用布局的整除函数和无设备预编译入口。内核生成与运行时调用共用 `mega_moe_source`。独立版本签名参与 JIT 缓存键。

## 编译与调用

在已有的 `l00961550_vllm035_dsv41` 容器内，从本分支仓库根目录运行。验证环境为 AArch64、Python 3.12、GCC 12、Torch 2.13、torch_npu 2.13、CANN 9.3.0.P253。请使用不含空格或 shell 特殊字符的源码与缓存路径，上游 JIT 通过 shell 调用编译器。

```bash
bash csrc/npu/deep_gemm/build.sh
```

此命令将扩展构建到 `afd_deep_gemm/_C*.so`，用全新缓存为 dav-3510 分别预编译容量为 4096 和 128 的内核，检查 ELF 及二次命中，并检查没有初始化 NPU。成功标志为两条 `JIT_OK` 和 `BUILD_OK`。无需安装到系统 Python。修改主机头文件后重新执行构建。设备头文件参与 JIT 哈希。

在其他脚本中使用时先加载运行环境，再显式选择模块。已编译的扩展可通过以下方式导入。

```bash
source csrc/npu/deep_gemm/env.sh
export PYTHONPATH="$PWD/csrc/npu/deep_gemm${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import afd_deep_gemm as dg; print(dg.__version__, dg._C.__file__)'
```

使用 `dg.SymmBuffer`、`dg.transform_weights_for_mega_moe`、`dg.fp8_fp4_mega_moe`。输入格式、共享专家、累计计数、可选 RMSNorm、低延迟选择和缓冲区复用的约束见 [inference.py](afd_deep_gemm/mega/inference.py)。保留 `set_dry_run` 和 `get_jit`。独立的 `dg.precompile(..., arch=3510)` 只编译并返回缓存目录，无需 HCCL 进程组。正常执行按当前设备探测架构。

## 八卡对比

确认 0–7 卡均已空闲并可独占后再从容器内运行。通过 V6 使用下文的 `--npu` 命令即可自动等候空闲。

```bash
bash csrc/npu/deep_gemm/compare.sh --warmup 10 --steps 100
```

从开发机的 `npu-relay6` 目录使用已登记仓库时，等价流程如下。

```bash
./relay run afd-dg-megamoe --wait --timeout 1800 -- bash csrc/npu/deep_gemm/build.sh
./relay ranks
./relay run afd-dg-megamoe --npu --wait --timeout 7200 -- bash csrc/npu/deep_gemm/compare.sh
```

每个后端使用独立的 8 进程 HCCL 作业和独立缓存。先复制镜像 `/opt/deep-build-cache/dg_jit` 下唯一匹配的预编译项，再分别从空缓存运行镜像版本与迁移版本。脚本针对上述镜像，缺失预编译项会报错。输出目录为 `build/ab.*/`，含三个后端的日志、逐卡 JSON、内核和 `summary.json`。临时的 BF16 参考张量在脚本退出时清理。

- EP8，416 个路由专家、1 个共享专家、Top6、隐藏维 5120、中间维 2304。FP8 激活及共享权重、FP4 路由权重、BF16 输出，SwiGLU clamp 为 7。使用固定种子合成张量，按固定专家排列均衡路由。没有加载模型权重。
- 实测 4096 行 prefill 及 128 行 bounded replay 对应的单次算子调用，复用同一容量 4096 的缓冲区，使用默认低延迟选择。独立的容量 128 编译检查不参与性能对比。
- 逐卡核对变换后权重和输入 SHA-256、每个专家实际接收数、输出有限性、重复运行和参考输出 BF16 位模式。还核对生成的内核源码及编译选项。JIT、转换、准备输入和带累计计数的校验调用都在计时区间外。
- 每步取 8 卡本地 NPU Event 间隔的最大值，再统计均值、p50、p95。吞吐为每卡行数乘 8 再除以平均秒数。只衡量同步算子，不能直接换算成多层模型的端到端吞吐。

## 首次实测

代码提交 `0f40f9b9`，2026-12-22，8 张 Ascend 950。单位为 ms，均值取上述 100 步。两档的路由计数通过，所有输出与镜像参考逐位相同。

| 每卡行数 | 镜像预编译 | 镜像重新 JIT | AFD 重新 JIT | AFD 相对预编译 |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 2.472083 | 2.471891 | 2.469732 | −0.095% |
| 128 | 0.618476 | 0.618892 | 0.618751 | +0.045% |

不同目录下编译会将不同的文件路径写入内核。一次独立复核中，仅添加 `-fmacro-prefix-map=<迁移头文件目录>=<镜像头文件目录>`，迁移版 4096 内核就与镜像的整个 `kernel.o` 逐字节相同。正式计时使用各自真实目录，未做映射。
