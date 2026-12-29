# A5 单机 DeepSeek V4.1 Flash 1017 异步 DeepGEMM 离线调测

这是待实机验证的 VA035 专用分支。运行前核对[镜像和构建依赖](../../../docs/installation.md#va035-offline-flash-experiment)以及[环境变量](../../../docs/configuration.md#va035-offline-flash-experiment)。
A 使用 NPU 0–3，DP4、TP1、PCP1、DCP1。F 使用 NPU 4–7，静态 EP4，每层每卡 96 个路由专家。两组均为 PP1。仅运行文本 prefill，真实权重和 tokenizer，关闭 APC，输出一个 token。不要从通用服务入口启动。

## 准备

在联网机器上可用下列命令从个人 fork 重建单分支 bundle。已下载 bundle 时可跳过此步。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch -b feat/va035-dsv41-dg-megamoe \
  https://github.com/Nova-xiao/afd-plugin.git afd-export
git -C afd-export bundle create ../afd-va035.bundle refs/heads/feat/va035-dsv41-dg-megamoe
sha256sum afd-va035.bundle > afd-va035.bundle.sha256
```

将两个文件按二进制传到宿主机与容器同路径挂载的工作目录。进入该目录，将 CONTAINER 设为目标容器名后执行下列命令。历史 LFS 数据集与本次测试无关。无需把任何数据集下载到 A5。

```bash
sha256sum -c afd-va035.bundle.sha256
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch -b feat/va035-dsv41-dg-megamoe afd-va035.bundle afd-va035
cd afd-va035
git rev-parse HEAD
export CONTAINER=vllm035_dsv41
export MODEL_PATH=/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1
bash afd_va035_offline.sh build && bash afd_va035_offline.sh check
```

脚本在宿主机通过 `docker exec` 调用容器。VA035 构建仓内的 `afd_deep_gemm` 扩展，预编译三个异步内核。选择 Native URMA 后，同步内核在加载模型时按实际形状编译。镜像内的 `deep_gemm` 继续提供 mHC 和 BF16 Gate。无需安装 AFD OPP。请使用无空格的工作目录。

- `build` 只读取容量参数 `AFD_MAX_MBT`，默认 8192，最大 131072。计划测 8K、16K、32K 时，准备阶段直接运行 `AFD_MAX_MBT=32768 bash afd_va035_offline.sh build`，后续共用这份构建。
- 扩展和 JIT 缓存保存在 `csrc/npu/deep_gemm/build/va035-max<最大MBT>/`。构建成功后 `va035-current` 指向最新版本，每次运行启动时固定使用该版本。首次切换到此版本、更新算子源码或提高最大 MBT 时重新构建。
- 运行时设置 `AFD_MBT` 和 `AFD_DG_MERGE_LIMIT`，默认分别为 8192 和 4。每个 A 的实际 MBT 受构建时指定的最大值约束。单槽物理行数按最大 MBT 的一半向上取整到 2 的幂，最小 4096，最大 65536。归并容量固定为 8。
- `smoke` 和 `accuracy` 复用当前构建和运行时归并上限，固定使用 MBT 8192。要运行这两项，请将最大 MBT 设为至少 8192。
- 推荐按 `build → check → full → benchmark` 顺序运行。需要定位单个阶段的问题时，可单独运行下文的各项检查。

## 一次加载完成冒烟、精度和校准

`full` 在一个 4A4F 进程组内加载一次 A 模型和 F 专家。先用第 0 层权重做双槽冒烟，再用真实路由检查 8 道长题和 8 道短题，最后恢复强制均衡路由，按指定负载预热并校准 KV。中途保持通信窗口和票据序号连续，最后统一排空。单独运行 `smoke` 可额外隔离验证首层加载和退出。

```bash
bash afd_va035_offline.sh full && bash afd_va035_offline.sh benchmark
```

- `full` 的每个 DP 必须能在一步内调度两条 4K 精度请求，即输入长度乘请求数至少 8192。较小负载请分开运行 `smoke`、`accuracy` 和 `calibrate`。
- `summary.json` 的 `smoke`、`accuracy` 和 `kv_bytes` 分别记录三步结果。精度阶段另存 `accuracy.json` 和 `accuracy_path*.json`。校准使用常驻进程观测到的显存峰值，可能比单独校准保守。全部检查通过才更新公共 `calibration.json`。
- `benchmark` 独立冷启动，读取同一配置的校准记录。单项模式和 Native 用法保持可用。

## 4K 请求与 DeepSelect

Flash 1017 的 C1 索引候选覆盖 `2048 × 8 = 16384` 个 token。VA 9191355f 在
`max_model_len` 小于该值时会禁用 MQA + DeepSelect，即使后端配置仍显示 `deep_select`。
两组都设 `max_model_len=16384` 并开启 chunked prefill，以满足 vLLM 对上下文上限和调度预算的校验。
默认原生每个 DP 的预算为 4096，AFD 每个 A 的预算为 8192。两条 4K 请求能在同一步调度，
AFD 的 DBO 再拆成两个 4096 行的微批。实测时仍检查实际行数。旧配置的原生结果和 KV 校准需重新生成。

## 前后 20 层耗时与 Native URMA 基线

`AFD_DG_LAYER_TIMING=1` 在 `benchmark` 和 `native-benchmark` 的稳态区间记录 NPU Event，默认关闭。单独切换计时开关可以沿用同一版本的校准。两套方案都以一张卡的一次真实父 forward 为一个样本，排除预热、探测和空跑。AFD 计 A 卡的计算流，包含等待 F 返回的时间。Native 计每张 EP 卡的计算流。端到端吞吐仍看 `input_tps`。

下例固定 4K 输入、全机每步 32 条请求。AFD 每个 A 处理 8 条，Native 每卡 4 条。两边各自对照 MTE 与 URMA。首次跑新版本先构建并做 Native 精度对照。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MAX_MBT=32768 AFD_MBT=32768 NATIVE_MBT=16384
    export AFD_DG_MERGE_LIMIT=4 AFD_DG_SOURCE_ORDER=interleaved
    export AFD_DG_LAYER_TIMING=1 AFD_DG_FFN_PROFILE=0
    bash afd_va035_offline.sh build
    for backend in mte urma; do
        NATIVE_DG_COMBINE_TRANSPORT=$backend bash afd_va035_offline.sh native-accuracy
        NATIVE_DG_COMBINE_TRANSPORT=$backend bash afd_va035_offline.sh native-benchmark
    done
    export AFD_DG_DISPATCH_TRANSPORT=mte
    for backend in mte urma; do
        export AFD_DG_COMBINE_TRANSPORT=$backend
        bash afd_va035_offline.sh calibrate
        bash afd_va035_offline.sh benchmark
    done
)
```

- `NATIVE_DG_COMBINE_TRANSPORT=mte` 默认使用镜像 fd5d22d。选 `urma` 时，同步 EP8 使用仓内同步 DG 的对称区、JIT 和算子入口。仅远端 BF16 结果改用 URMA，本卡回写和 Dispatch 沿用 MTE。保留镜像的权重打包、Gate、mHC、FlashMLA、共享专家融合及 384+32 专家配置。要求八卡 UBC_CTP 和 HCOMM 可用。启动时通过 EP 组交换端口，首轮检查每卡实际 URMA 内核提交数 `first_generate_urma_launches`，失败直接报错。
- 先看 AFD 运行目录的 `layer_timing.csv`。每段列出当前结果和同口径 Native 基线的平均耗时、P50、P95、占比。基线行的 `current_minus_reference_ms` 为当前均值减该基线均值，正值表示当前更慢。比较同传输的两行即可判断差距集中在哪一段。只对公共配置、均匀请求长度和全机每步 token 总量相同的计时运行自动对比。偏斜负载单独分析。计时基线按传输和每步 token 数分开保存，关闭计时的基线另存。吞吐比值分别为 `ratio_to_native` 和 `ratio_to_native_urma`。
- `layers_0_19` 和 `layers_20_39` 分别统计全量输入段和保留后缀段。取最早进入第 0 层到最后退出第 39 层的设备时间。以最晚退出第 19 层、最早进入第 20 层为分界。两者之间若有前后段交错，记入 `mixed`，若有切换间隔，记入 `transition`。父 forward 内首层前和末层后的时间归入 `outside`。五段合计为父 forward 耗时。各段占比按该段耗时之和除以父 forward 耗时之和计算。计时点只记录事件，整轮结束后统一读回。
- `summary.json` 的 `layer_timing.pooled` 合并所有 rank 的原始样本，`by_rank` 保留每卡分布。`mean_front_rows` 和 `mean_replay_rows` 为该 rank 每个父 forward 在第 0、20 层实际处理的平均行数，`replay_children` 统计进入后段的微批数分布。跳过后段的微批不计入后段行数。逐次数据见 `A*.json` 的 `steady.calls[].layers`。正式吞吐复测请关闭计时。

## FFN 流水打点

更新本版本后先重建一次扩展。运行时 `AFD_DG_FFN_PROFILE=0` 关闭（默认），`1` 记录每次领取的流水汇总，`2` 增加逐组回写和代码段打点。支持四种拉取与回写组合。首次切换会在预检阶段准备对应 JIT 内核。开关写入校准签名，切换后需重新校准。直接使用 `benchmark` 即可采集，不依赖 msprof，也无需改动 DP、TP 或 DBO。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export AFD_MAX_MBT=32768 AFD_MBT=32768 INPUT_LEN=4096
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_MERGE_LIMIT=4
    export AFD_DG_DISPATCH_TRANSPORT=mte AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_DISPATCH_ROWS_PER_STEP=2 AFD_DG_COMBINE_ROWS_PER_STEP=2
    export AFD_DG_COMBINE_INFLIGHT_GROUPS=1 AFD_DG_FFN_PROFILE=2
    bash afd_va035_offline.sh build  # 更新后只需一次
    bash afd_va035_offline.sh calibrate
    bash afd_va035_offline.sh benchmark
)
```

先看 benchmark 输出目录的 `ffn_pipeline.csv`，选 `phase=steady`。按 F、层段、物理槽数和独立 A 卡数分别统计。每条记录沿用 `steady_merge` 的原始票据边界，排除空轮询、关闭和预热。校准或其他有独立区间的运行按 probe、profile 等区间统计，未划分区间的运行标为 all。原始 `pipeline-F*.json` 按每张 F 的有效领取顺序保存，可和同一目录的 `F*.json` 中的 `claim_sizes`、有效回执对应。队列排空后分批读回。`1` 档每次提交保留 256 字节设备数据。`2` 档按单槽容量、归并上限和最偏的专家分布预留。上例每次 F 提交（含空轮询）保留 26,688 字节，另有分配器开销。主机只保存有效领取和实际组数。

`2` 档还会生成两张表。复测两组在途时，将 `AFD_DG_COMBINE_INFLIGHT_GROUPS` 改为 `2` 后重跑 `calibrate` 和 `benchmark`。

- 先看 `ffn_group_summary.csv`，筛选 `phase=steady`，固定 `f_rank`、`layers`、`sources` 和 `width`。比较 `middle` 和 `last` 的 `mean_wait_cycles`、`dispatch_progress_pct`、`activation_pct`、`idle_pct`，以及其中仅剩回执的 `drain_only_pct`、窗口满且该轮无进展的 `full_idle_pct`。单组任务单看 `only`。
- `ffn_groups.csv.gz` 给出每次领取内每组首末投递、首次查询、末次查空、看到写回执和本核发布的周期。采样范围为每张 F 上与 AIC0 配对的 AIV1。看到回执的时间受轮询间隔影响。按任务统计在途时间用 `ffn_pipeline.csv` 的 `cq_pending_cycles`，多组重叠已去重。详细口径见[逐组回写](../../../csrc/npu/deep_gemm/SWEEP.md#查看每组回写)。

- 先比较前 20 层单来源和多来源的 `dispatch_wait_pct`，再看 `other_half_pct` 和中途新增来源比例 `new_other_half_pct`。前者高、后者也高，说明输入等待明显且拉取中途已有其他 A 的任务可供预取。是否有空余带宽仍需单独验证。
- 如果 `ring_wait_pct` 高，优先检查回写对输出环复用的阻塞。结合 `push_tail_cycles` 和 `drain_cycles` 判断是否集中在末尾。后 20 层单独分析，避免小任务固定成本混入。
- 参见[单算子对照与指标定义](../../../csrc/npu/deep_gemm/SWEEP.md#ffn-流水打点)。打点会扰动时序，正式吞吐应关掉打点重新校准后测量。回传分析保留 `summary.json` 和 `ffn_pipeline.csv`，`2` 档同时保留上述两张表。

## 调整 MBT 和 DP 负载

在宿主机设置[实验参数](../../../docs/configuration.md#va035-offline-flash-experiment)。不传参数沿用原来的 4K 满批配置。
更换构建、实际 MBT 或 DP 负载后先执行 `calibrate`，再执行 `benchmark` 或 `profile`。仅改变归并上限或来源读取顺序可复用校准结果。
下面每个括号内的环境变量只对本组命令生效。先清除旧设置，避免前一次实验的参数串入下一次。

### 固定 Native，增大 AFD 的 MBT

```bash
unset AFD_MBT NATIVE_MBT INPUT_LEN DP_INPUT_LENS DP_BATCH_SIZES AFD_DG_MERGE_LIMIT AFD_DG_SOURCE_ORDER
# 已有最大 MBT 至少 32768 的构建时跳过下一行
AFD_MAX_MBT=32768 bash afd_va035_offline.sh build
NATIVE_MBT=4096 bash afd_va035_offline.sh native-benchmark
(
    set -e
    export INPUT_LEN=4096
    for AFD_MBT in 8192 16384 32768; do
        export AFD_MBT
        bash afd_va035_offline.sh calibrate
        bash afd_va035_offline.sh benchmark
    done
)
```

保持 4K 请求时，三个预算分别对应每个 A 每次 forward 处理 2、4、8 条请求。DBO 将其拆成两个微批，每个微批分别有 4096、8192、16384 行。
按算子布局计算，最大 MBT 8192 时每卡对称窗口为 1110 MiB，最大 MBT 32768 时为 2974 MiB。使用同一构建时，降低运行时 MBT 或归并上限会保留这块分配。比较吞吐时查看 `input_tps`，同时记录每步处理量和 `dp_latency`。

### 给不同 DP 分配不同负载

两个列表按 DP rank 从 0 开始排列，AFD 填 4 项，Native 填 8 项。每个 DP 内的请求等长。
同一组的所有 DP 使用相同的 MBT。每步实际调度上限是该 DP 的请求数乘以单条长度，短请求不会额外补满 MBT。
不指定请求数时，各 DP 统一取 MBT 除以最长请求长度的整数部分。

下例保持每个 A 每步两条请求，实际分别调度 8192、8192、4096、2048 个 token。

```bash
(
    set -e
    export AFD_MBT=8192 DP_INPUT_LENS=4096,4096,2048,1024
    bash afd_va035_offline.sh calibrate
    bash afd_va035_offline.sh benchmark
    bash afd_va035_offline.sh profile
)
```

下例沿用最大 MBT 至少为 16384 的构建，固定请求长度，只修改各 DP 每步的请求数。两组每步合计均为 10 条 4K 请求。
Native 各 rank 仍受每卡 MBT 约束。

```bash
(
    set -e
    export INPUT_LEN=4096
    NATIVE_MBT=8192 DP_BATCH_SIZES=2,2,1,1,1,1,1,1 bash afd_va035_offline.sh native-benchmark
    export AFD_MBT=16384 DP_BATCH_SIZES=4,3,2,1
    bash afd_va035_offline.sh calibrate
    bash afd_va035_offline.sh benchmark
)
```

若同时指定两个列表，逐 rank 检查乘积不超过对应 MBT。例如 `DP_BATCH_SIZES=4,3,2,1` 配合 4K 输入至少需要 16384 的 MBT。
要单独比较 AFD 负载偏斜，可在相同 MBT 下对比 `2,2,2,2` 和 `3,2,2,1`，保持总请求数相同。
性能输入由原有八个模板轮换、截取或重复构造。冒烟和精度模式始终使用原来的输入与批量。
自定义校准按目标负载预热和检查，原配置继续执行单条、混合长度和不同 DP 进度的附加检查。

### 核对实际负载

- `preflight.json` 与 `summary.json` 的 `dg_build` 记录最大 MBT、单槽行数、归并容量和每卡对称窗口字节数。`summary.json` 的 `merge_limit` 记录本次运行的归并上限。
- `preflight.json` 的 `shape` 和 `summary.json` 的 `workload` 给出 MBT、各 DP 请求长度和请求数。`effective0.json` 等文件记录各 rank 实际的 `mbt`、`budget` 和 `slots`。
- `A*.json` 的 `probe.schedules` 和 `steady.calls` 可核对调度结果、输入行数与微批划分。若实际批次偏离目标，测量会失败。
- `dp_completed_tokens` 给出公共稳态窗口内各 DP 完成的输入 token 数。`input_tps` 用这些 token 的总和除以窗口秒数。`including_drain_tps` 使用全部请求和完整墙钟时间。
- 仅在各自负载均匀、输入长度一致且公共环境匹配时自动关联最近一次 Native 结果。`native_workload` 给出关联的配置。负载偏斜时分别读取两份 `summary.json` 比较，注意各 DP 的排空时间。
- 若公共稳态窗口不足每个 DP 各 100 批，增大 `AFD_STEPS` 后重新校准并测试。一次只保存最新的校准记录。

## Combine 无损压缩

`AFD_DG_COMBINE_COMPRESS` 默认 `0`。所有 rank 一起切换，首次更新重新构建。以下命令固定双向 URMA 的链路分配，在每次切换后重新校准、检查精度，再单独测吞吐。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=32768 AFD_DG_MERGE_LIMIT=4
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0
    export AFD_DG_DISPATCH_TRANSPORT=urma AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_DISPATCH_MESH_AIVS=8 AFD_DG_DISPATCH_P1_AIVS=0
    export AFD_DG_COMBINE_P1_AIVS=8 AFD_DG_COMBINE_MESH_AIVS=0
    export AFD_DG_SEND_BUCKET=0 AFD_DG_EARLY_REDUCE=0 AFD_DG_DISPATCH_DEDUP=0
    AFD_MAX_MBT=32768 bash afd_va035_offline.sh build
    for compress in 0 1; do
        export AFD_DG_COMBINE_COMPRESS="$compress"
        bash afd_va035_offline.sh full
        bash afd_va035_offline.sh benchmark
    done
)
```

核对两份 `summary.json` 的 `combine_compress` 和 `input_tps`。改用 MTE 回写时设置 `AFD_DG_COMBINE_TRANSPORT=mte`、`AFD_DG_COMBINE_P1_AIVS=0`、`AFD_DG_COMBINE_MESH_AIVS=0`、`AFD_DG_COMBINE_INFLIGHT_GROUPS=1`。单槽不足 4,096 个 token 时走原始 BF16 路径。[单算子报告](../../../csrc/npu/deep_gemm/SWEEP.md#combine-无损压缩)的回退率来自合成输入，真实模型有自己的指数分布。

## A 侧提前规约

`AFD_DG_EARLY_REDUCE` 默认 `0`。设为 `1` 时，[A.Recv](../../../csrc/npu/deep_gemm/ASYNC.md#a-侧提前规约) 可以在共享专家计算和 F 回写期间，先规约已经到齐的 token。保留现有 Dispatch、Combine 和端口分配配置，所有 rank 同步切换。首次更新需重建，此后每组先跑校准和精度，再独立测吞吐。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=32768 AFD_DG_MERGE_LIMIT=4
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0
    AFD_MAX_MBT=32768 bash afd_va035_offline.sh build
    for early in 0 1; do
        export AFD_DG_EARLY_REDUCE="$early"
        bash afd_va035_offline.sh full
        bash afd_va035_offline.sh benchmark
    done
)
```

在两份 benchmark 的 `summary.json` 中核对 `early_reduce`，对比 `input_tps`。上例固定 URMA 回写，MTE 回写同样支持此开关。

## A 侧路由分桶

`AFD_DG_SEND_BUCKET=1` 开启[按专家整理路由](../../../csrc/npu/deep_gemm/README.md#a-侧路由分桶)，默认 `0`。门限按每次 A.Send 的实际 token 数判断，达到 5120 才走分桶。4K 等长请求、满批且 DBO 平分时，MBT 8192 的每槽 4096 行仍走原路径，MBT 32768 的每槽 16384 行走分桶。回放后行数下降时按每次发送重新判断。F 侧归并宽度不影响门限。

先重建一次扩展。下例固定通信方式和去重配置，对每个开关值重新校准并单独测吞吐。可将 Dispatch 或 Combine 独立切换为 `mte` 或 `urma`，也可把 `AFD_DG_DISPATCH_DEDUP` 改为 `1` 后重复对照。Native 保持原样。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=32768 AFD_DG_MERGE_LIMIT=4
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_DISPATCH_TRANSPORT=mte
    export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_DISPATCH_DEDUP=0
    export AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0
    AFD_MAX_MBT=32768 bash afd_va035_offline.sh build
    for bucket in 0 1; do
        export AFD_DG_SEND_BUCKET="$bucket"
        bash afd_va035_offline.sh full
        bash afd_va035_offline.sh benchmark
    done
)
```

在 benchmark 的 `summary.json` 中对比 `input_tps`。`send_bucket` 记录开关，`steady_send_bucket.tickets` 是稳态 A.Send 总次数，`steady_send_bucket.bucketed` 是开启开关且达到门限的次数。两项按一张 F 收到的归并前票据和行数推算，每次发送只计一次。单独的 `smoke` 和 `accuracy` 使用 MBT 8192，建议用[单算子对照](../../../csrc/npu/deep_gemm/SWEEP.md#a-侧路由分桶)核对大输入的分桶结果。

## Dispatch 输入去重

`AFD_DG_DISPATCH_DEDUP` 默认 `0`。设为 `1` 后，同一个 A 槽中的 token 在同一张 F 命中多个专家时只跨卡拉一次输入和 scale。不同来源和两个微批仍分开处理。MTE 和 URMA Dispatch 都可开启，Combine 独立选择。Native 基线不受影响。

更新后重建一次。以下固定 MBT 32K、交错读取和 URMA Combine，每组先用 `full` 验证精度并校准，再独立测吞吐。所有 rank 的开关须一致。切换开关后重新校准。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=32768 AFD_DG_MERGE_LIMIT=4
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0
    AFD_MAX_MBT=32768 bash afd_va035_offline.sh build
    for dispatch in mte urma; do
        export AFD_DG_DISPATCH_TRANSPORT="$dispatch"
        for dedup in 0 1; do
            export AFD_DG_DISPATCH_DEDUP="$dedup"
            bash afd_va035_offline.sh full
            bash afd_va035_offline.sh benchmark
        done
    done
)
```

在 `summary.json` 核对 `dispatch_transport`、`dispatch_dedup` 和 `input_tps`。诊断时把 `AFD_DG_FFN_PROFILE` 改为 `2`，重跑 `calibrate` 和 `benchmark`。开启去重后，在 `ffn_pipeline.csv` 按归并宽度和来源数对照 `mean_saved_reads`、`dedup_prefill_cycles` 和 `dispatch_wait_pct`。详见[计数口径与单算子验证](../../../csrc/npu/deep_gemm/SWEEP.md#dispatch-输入去重)。

## URMA 三路分流与 MTE 双路配置

每张 F 的同一组 32 个 AIV1 负责读和写。两个方向独立分配核数，每个方向的 Mesh 和 P1 核数之和最多为 32，其余核走 P2。下例按 Mesh/P1/P2 顺序分配，Dispatch 用 12/6/14，Combine 用 11/5/16。这是一组测试配置，尚未测定最优比例。

同一次 Dispatch 的 32 个 AIV1 统一使用 MTE 或 URMA。MTE 指定核数后，在一次建联中对同一块 GM 申请单路径和多路径两个地址。设 16 时，每个核域各用 8 核走单路径，8 核走多路径。MTE Combine 沿本核的读取地址回写。URMA Combine 单独分配平面，例如 `16:8` 表示 16 个主路读核、8 个 P1 写核和 24 个 P2 写核。

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `AFD_DG_DISPATCH_TRANSPORT` | `mte` | 全部读核统一使用 MTE 或 URMA。 |
| `AFD_DG_DISPATCH_MESH_AIVS` | `auto` | URMA 用前 N 核读 Mesh，`auto` 对应 0 核。MTE 的 `auto` 沿用默认建联，显式 N 将单路径核数平分到两个核域，其余走多路径。 |
| `AFD_DG_DISPATCH_P1_AIVS` | `0` | 紧接 Mesh 的 N 核读 P1。非零值要求 URMA Dispatch。 |
| `AFD_DG_COMBINE_TRANSPORT` | `mte` | 全部写核统一使用 MTE 或 URMA。 |
| `AFD_DG_COMBINE_MESH_AIVS` | `0` | 前 N 核写 Mesh。非零值要求 URMA Combine。 |
| `AFD_DG_COMBINE_P1_AIVS` | `0` | 在剩余写核中均匀选 N 核写 P1。非零值要求 URMA Combine。 |

升级后重建一次 VA035 扩展。请确认容器内能读取 `/etc/hccl_rootinfo.json`，也可将 `AFD_DG_ROOTINFO` 设为容器内的实际路径。读或写启用 P1 时，两个平面通过不同的 TCPStore 键交换监听端口。切换配置后运行 `full` 完成精度检查和校准，再单独运行 `benchmark`。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export AFD_MAX_MBT=32768 AFD_MBT=32768 INPUT_LEN=4096
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_MERGE_LIMIT=4
    export AFD_DG_DISPATCH_TRANSPORT=urma AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_DISPATCH_MESH_AIVS=12 AFD_DG_DISPATCH_P1_AIVS=6
    export AFD_DG_COMBINE_MESH_AIVS=11 AFD_DG_COMBINE_P1_AIVS=5
    export AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0 AFD_DG_DISPATCH_DEDUP=0
    export AFD_DG_COMBINE_INFLIGHT_GROUPS=1
    bash afd_va035_offline.sh build
    bash afd_va035_offline.sh full
    bash afd_va035_offline.sh benchmark
)
```

切换核数时保留同一份构建，重新启动进程。以下命令复测之前的两路配置。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export AFD_MAX_MBT=32768 AFD_MBT=32768 INPUT_LEN=4096
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_MERGE_LIMIT=4
    export AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0 AFD_DG_DISPATCH_DEDUP=0
    export AFD_DG_COMBINE_INFLIGHT_GROUPS=1
    export AFD_DG_DISPATCH_P1_AIVS=0 AFD_DG_COMBINE_MESH_AIVS=0
    for transport in urma mte; do
        export AFD_DG_DISPATCH_TRANSPORT="$transport"
        for pair in auto:0 0:0 32:0 16:0 16:8; do
            export AFD_DG_DISPATCH_MESH_AIVS="${pair%:*}"
            export AFD_DG_COMBINE_P1_AIVS="${pair#*:}"
            bash afd_va035_offline.sh full
            bash afd_va035_offline.sh benchmark
        done
    done
)
```

对照各次 `summary.json` 的 `input_tps`。先在同一种传输方式内对比默认选路、0、32 和 16 个主路核，再固定读核数比较两种传输方式。`16:8` 对 `16:0` 单独检验双平面回写。核对 `dispatch_transport`（始终为 `mte` 或 `urma`）、`dispatch_mesh_aivs`（自动模式为 `null`）、`dispatch_p1_aivs`、`combine_mesh_aivs` 和 `combine_p1_aivs`。详细打点只采样 0 号 AIV1，混合读取时该核走 Mesh。

显式 MTE 测试沿用双路实验环境，设置 `HCCL_OP_EXPANSION_MODE=AIV` 并取消 `HCCL_NPU_SOCKET_PORT_RANGE`。`summary.json` 的 `dg_build.paired_mte` 和 `mesh_aivs_per_domain` 记录建联方式和两个核域的主路核数。多路径由硬件选路。先用[通信单测](../../../csrc/npu/deep_gemm/SWEEP.md#物理端口验证)验证实际流量。

完成对应配置的 `full` 后，保留相同环境变量，另跑 `AFD_DG_PORT_CHECK=1 bash afd_va035_offline.sh benchmark`。容器内需能读取 rootinfo 并执行 `hccn_tool`。可通过 `AFD_DG_HCCN_TOOL` 指定容器内路径。`RUN_DIR/port_flits.csv` 按 F 卡汇总整个 `serve` 阶段（含预热及收尾）的 RX/TX 业务 FLIT，`port_flits_by_port.csv` 列出逐口流量和占比，`flits/` 保存逐口起止值。接收侧看 `rx_{mesh,p1,p2}_pct`，回写侧看 `tx_{mesh,p1,p2}_pct`。端口采集失败时 `summary.json` 的 `port_issues` 会记录原因。测正式吞吐时保持 `AFD_DG_PORT_CHECK=0`。

## 调整 URMA Combine 在途组数

`AFD_DG_COMBINE_INFLIGHT_GROUPS` 限制拆分版 FFN 每条 URMA 回写队列同时等待确认的组数。默认 1。设为 2 或 3 时，上一组回执到达前可继续投递后续组。每组仍为 16 个输出块，沿用 48 块输出缓冲区。MTE Combine 只接受 1，Native 基线独立。详见[单算子对照](../../../csrc/npu/deep_gemm/SWEEP.md#调整-urma-combine-在途组数)。

升级后重建一次 VA035 主机扩展。首次使用新组数时预检会 JIT 编译 FFN。每档重新执行 `full` 或 `calibrate`，随后单独测吞吐。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export AFD_MAX_MBT=32768 AFD_MBT=32768 INPUT_LEN=4096
    export AFD_DG_MERGE_LIMIT=4 AFD_DG_SOURCE_ORDER=interleaved
    export AFD_DG_DISPATCH_TRANSPORT=mte AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_DISPATCH_ROWS_PER_STEP=2 AFD_DG_COMBINE_ROWS_PER_STEP=2
    export AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0
    bash afd_va035_offline.sh build
    for groups in 1 2 3; do
        export AFD_DG_COMBINE_INFLIGHT_GROUPS="$groups"
        bash afd_va035_offline.sh full
        bash afd_va035_offline.sh benchmark
    done
)
```

对照 `summary.json` 的 `combine_inflight_groups` 与 `input_tps`。诊断时单独打开 `AFD_DG_FFN_PROFILE=2`，重新校准和测试。按相同来源数、归并宽度和层段比较 `ffn_pipeline.csv` 的 `mean_peak_write_groups`、`mean_write_window_full`、`push_tail_cycles` 与 `dispatch_wait_pct`，检查是否真的用到多组以及回写和拉取的等待变化。

## 调整 FFN 每轮通信行数

`AFD_DG_DISPATCH_ROWS_PER_STEP` 和 `AFD_DG_COMBINE_ROWS_PER_STEP` 分别控制每个 AIV1 每轮最多拉取、回写多少行。两者默认均为 2，分别接受 1 到 8 的整数，适用于 MTE 和 URMA。它们只作用于拆分版 FFN，保持 MBT、归并上限和 Native 基线不变。详见[单算子对照](../../../csrc/npu/deep_gemm/SWEEP.md#调整每轮-dispatch-和-combine-行数)。

升级后重建一次 VA035 扩展。参数在启动时读取，每个新组合在预检时生成对应的 FFN 内核。切换任一行数后执行 `full` 或 `calibrate`，再用相同配置单独执行 `benchmark`。以下固定 Combine 为 2，对照 Dispatch 的三档设置。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export AFD_MAX_MBT=32768 AFD_MBT=32768 INPUT_LEN=4096
    export AFD_DG_MERGE_LIMIT=4 AFD_DG_SOURCE_ORDER=interleaved
    export AFD_DG_DISPATCH_TRANSPORT=mte AFD_DG_COMBINE_TRANSPORT=urma
    export AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0
    export AFD_DG_COMBINE_ROWS_PER_STEP=2
    bash afd_va035_offline.sh build
    for rows in 2 4 8; do
        export AFD_DG_DISPATCH_ROWS_PER_STEP="$rows"
        bash afd_va035_offline.sh full
        bash afd_va035_offline.sh benchmark
    done
)
```

检查 `summary.json` 中的 `dispatch_rows_per_step`、`combine_rows_per_step` 和 `input_tps`。诊断时可打开 `AFD_DG_FFN_PROFILE=1` 再校准和测试，按相同来源数、归并宽度和层段比较 `ffn_pipeline.csv`。

## URMA Dispatch 与 Combine 对照

保持 `AFD_DG_DISPATCH_MESH_AIVS=auto` 和 `AFD_DG_COMBINE_P1_AIVS=0` 时，`AFD_DG_DISPATCH_TRANSPORT` 控制 F 从 A 拉取 FP8 输入和 scale，`AFD_DG_COMBINE_TRANSPORT` 控制 F 向 A 回写 BF16 结果。两者默认 `mte`，可独立切换为 `urma`。双向 URMA 时每个端点使用 64 条队列，单方向使用 32 条。需要八卡具备 UBC_CTP 链路及可用的 HCOMM 队列。八卡通过已有的 TCPStore 在启动时交换端口，运行中不增加主机集合通信。Native 对照由独立的 `NATIVE_DG_COMBINE_TRANSPORT` 控制。

升级后通过 `build` 重建一次主机扩展。首次切换模式时预检会编译对应的 FFN 设备内核。内核签名和队列占用随传输方式改变，切换后先执行 `full` 或 `calibrate`，再运行独立的 `benchmark`。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=32768 AFD_DG_MERGE_LIMIT=4
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=0 AFD_DG_LAYER_TIMING=0
    AFD_MAX_MBT=32768 bash afd_va035_offline.sh build
    for dispatch in mte urma; do
        export AFD_DG_DISPATCH_TRANSPORT="$dispatch"
        for combine in mte urma; do
            export AFD_DG_COMBINE_TRANSPORT="$combine"
            bash afd_va035_offline.sh full
            bash afd_va035_offline.sh benchmark
        done
    done
)
```

确认 `summary.json` 和四份 `F*.json` 的 `dispatch_transport`、`combine_transport` 一致。先检查双槽回写和真实路由精度，再对照 `input_tps`、`dp_latency` 和 `steady_merge`。通道创建失败会报错，不能把失败的运行当作 MTE 样本。

诊断时固定 `AFD_DG_COMBINE_TRANSPORT=urma`，只切换 Dispatch。设置 `AFD_DG_FFN_PROFILE=1 AFD_DG_LAYER_TIMING=1` 后分别重跑 `calibrate` 和 `benchmark`，对照 `ffn_pipeline.csv` 的 AIC 等待输入占比、读写 CQ 未就绪次数和 `layer_timing.csv` 的前后 20 层耗时。

## 跨卡交错读取对照

`AFD_DG_SOURCE_ORDER` 默认 `contiguous`，按归并顺序读取每个来源。设置为 `interleaved` 后，F 在每个专家内部按 [Native DG 的互质步长](../../../csrc/npu/deep_gemm/README.md#va035-同层归并)交错拉取已领取的多张 A 卡的数据。同一张 A 的两个微批按一个物理来源计数。只收到一张 A 的数据时仍连续读取。无额外等待，不改变归并上限、工作区或通信协议。

升级后需重新构建一次。下面固定默认负载，先跑完整校验，再用相同的校准预算各测一次性能。两次 `benchmark` 独立启动。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=8192 AFD_DG_MERGE_LIMIT=4
    AFD_MAX_MBT=8192 bash afd_va035_offline.sh build
    AFD_DG_SOURCE_ORDER=interleaved bash afd_va035_offline.sh full
    for order in contiguous interleaved; do
        AFD_DG_SOURCE_ORDER="$order" bash afd_va035_offline.sh benchmark
    done
)
```

核对两份 `summary.json` 的 `source_order`、`merge_limit` 和各 F 的 `steady_merge`，比较 `input_tps` 和 `dp_latency`。归并宽度可能随时序变化，优先看 `cross_dp`。若需固定来源数，使用[单算子对照](../../../csrc/npu/deep_gemm/SWEEP.md)。Native 基线不受此参数影响。

## 同层归并对照

每个 F 独立轮转扫描 8 个槽。第一笔就绪任务确定层号，随后一轮扫描把已就绪的同层任务并入本次计算。跨 DP、同一 DP 的两个微批均可归并，各自的序号和 token 数可以不同。只有一笔也立即执行。每个来源仍用自己的票据和槽位接收结果。A 侧保留原来的双槽和 DBO 交接顺序。

`AFD_DG_MERGE_LIMIT` 在每次启动时设置，允许 1 到 8 的整数。上限 1 用作单任务基线。上限 8 允许一笔计算覆盖四个 DP 各自的两个槽。实际归并数取决于领取时同层任务的就绪情况。

以下对照沿用准备阶段的构建。固定负载后校准一次，依次测试各档，保留每次输出的 `RUN_DIR`。需要跑满八档时将循环列表改为 `1 2 3 4 5 6 7 8`。

```bash
(
    set -e
    unset DP_INPUT_LENS DP_BATCH_SIZES
    export INPUT_LEN=4096 AFD_MBT=8192 AFD_DG_MERGE_LIMIT=4
    bash afd_va035_offline.sh check
    bash afd_va035_offline.sh calibrate
    for limit in 1 2 4 8; do
        export AFD_DG_MERGE_LIMIT="$limit"
        for mode in smoke accuracy benchmark; do
            bash afd_va035_offline.sh "$mode"
        done
    done
)
```

- `smoke` 在各 F 验证空闲返回后，先让四个 A 的双槽都发布，再允许 F 领取，检查满宽归并和尾组。例如上限为 3 时，八笔任务分成 3、3、2。逆序接收结果后，各 A 依次单独执行同一输入，逐元素比对。仅冒烟阶段设置这两个同步点。
- `benchmark` 先比较 `summary.json` 中的 `input_tps` 和 `dp_latency`。再看 `steady_merge`，数组顺序为 F0 到 F3。每张卡分别报告 `layers_0_19` 和 `layers_20_39`。同一张卡同一阶段的 `mean_width = tickets / claims`，分子是原始任务数，分母是实际领取到任务的 FFN 调用次数。`by_width` 按实际归并份数统计调用次数，空闲和关闭均排除。
- `cross_dp` 统计包含多个 DP 的调用次数，`same_dp_both_slots` 统计包含同一 DP 两个槽的调用次数。一笔归并可同时满足两项。`merge_all_phases` 包括预热与测试，性能分析只用 `steady_merge`。
- 各 F 可独立分组。`F*.json` 的 `claim_sizes` 依次记录每次有效领取的份数，按此切分 `receipts` 中代号非零的记录即可还原每次归并。每张 F 都必须覆盖相同的原始任务集合。

## 建议顺序

每次只运行一条。确认 8 卡空闲、宿主机有足够内存容纳约 190 GiB 的共享 Engram 表及其他进程，检查共享内存、memlock 和容器内存额度。构建及预检不执行模型。首次 JIT 可能较慢。每条命令均打印新的 `RUN_DIR`。

```bash
bash afd_va035_offline.sh smoke
bash afd_va035_offline.sh native-accuracy
bash afd_va035_offline.sh accuracy
bash afd_va035_offline.sh calibrate
bash afd_va035_offline.sh native-benchmark
bash afd_va035_offline.sh benchmark
bash afd_va035_offline.sh profile
```

| 命令 | 判断依据 |
| --- | --- |
| `full` | 单次加载，顺序执行冒烟、精度和校准，性能测试另启 |
| `smoke` | 4A4F 加载第一层真实专家，每个 F 验证空闲恢复和满宽领取，A 双槽分别发出 128 行正负输入并逆序接收，与单独执行结果逐一核对，观察排空和退出。建议连跑两次 |
| `native-accuracy` | 可选。DP8 原生 VA 每卡一长一短，保存 16 个首 token |
| `accuracy` | 关闭专家强均，使用独立的保守 KV。每个 A 两道 4K 题和两道短选择题，验证首 token 和单条 4K 的空尾。已有同配置原生答案时还核对 token ID |
| `calibrate` | 强均开启，先用保守 KV，按配置预热并运行连续请求。按最紧张 A 卡生成校准文件 |
| `native-benchmark` | 可选。原生 VA DP8 默认每卡每批 4K，保留原生 384+32 专家配置，作为同工作量对照 |
| `benchmark` | 重新启动，核对校准签名，使用正式 KV。默认各 A 满批 8192 行、四个请求槽、两级异步队列、两个 DBO 微批。端到端吞吐按整机 8 卡折算 |
| `profile` | 单独运行 msprof。检查 `profile_index.csv` 和各角色目录，使用预热后最后三次真实满批。采集包含初始化和排空，禁止用此轮计算性能 |

若只调 AFD，可暂时跳过两条 native 命令。缺失对照时不能声称已和原生结果一致。性能模式真实计算 Gate，只替换专家 ID，输出不能用于精度验证。

## 结果解释

FlashMLA 工作区按 DBO 微批独立分配。A 侧加载时为微批 0 预留索引和 KV 的合计空间，微批 1 首次进入第 0 层 Attention 时做同样的预留。仅在第一次 4K 生成时检查每次 FlashMLA 调用的索引和 KV 地址区间，重叠则中止。`first_generate_min_calls` 中的 `workspace_s0` 和 `workspace_s1` 是各微批跨 A 卡的最小通过次数，双 4K 输入每个微批至少 40 次。原生对照仅有 `workspace_s0`。稳态计时不做地址检查。

- `effective0.json` 中的 `deepselect_eligible` 记录 VA 的实际选择条件。每个 A 进程的 `path*.json` 保存首次默认 4K generate 的调用计数，`first_generate_min_calls` 取各项的跨进程最小值。每个 4K 微批应至少有 8 次 MQA 和 9 次 DeepSelect TopK，C1 生产层额外选一次候选块。异步排空可能引入额外调用。
- A/F 共用一个八卡 HCCL 域。A 的两个 DBO 微批分别写入槽 0 和槽 1。每个槽保存 E4M3 激活、成对的 E8M0 缩放和 Top6 路由。F 在一条流上按就绪情况选择 DP 和槽。每个微批交出执行权后，恢复时领取自己的结果。
- 仅 VA035 离线构建启用空闲返回，独立算子测试仍按固定次数投递。
- 每个 F 在单条流上持续预投递，最多排队 8 次。设备扫描各 DP 的两个槽，有任务就领取。空闲约 1 秒返回一次，保留槽位进度，由 F 补投。A 无需按层通知。每个 A 收完最后一笔结果后通知排空并通过 `finish()` 发出 `closed`。F 收到所有 A 的排空通知后停止补投，等待已投递的调用退出。检查 `AFD_UNION_OK drain` 和启动器的 `PASS`。
- `summary.json` 按 F 分列 `F_idle_polls` 和 `F_close_polls`。两者均从真实任务和路由统计中剔除。冒烟时每个 F 的空闲次数应至少为 1。
- 启动器发现进程失败、启动 300 秒仍缺心跳或心跳中断 60 秒时，在本轮目录写入 `abort`。检测到标记的 worker 停止投递并跳过正常排空，启动器等 2 秒后清理残留进程。设备执行超时和整轮超时仍生效。
- `effective0.json` 记录生效配置。VA 原生配置阶段不启用双微批，专用 Worker 在分配工作区之前启用，创建两个微批。A 先装载语言模型和共享专家，F 只加载 MXFP4 分片。F 就绪后 A 才能做早期试跑。
- `A0.json` 至 `A3.json` 记录路径、微批行数、调度、NPU 耗时和墙钟完成时间。单条 4K 应拆成 2048+2048 行，尾部 0+128 行。两条 4K 应拆成 4096+4096 行，尾部 128+128 行。异步调度下对照 `probe.schedules` 中的在途请求和分配量。计时覆盖第一个微批进入语言模型至最后一个微批退出。每步不加跨 DP 屏障。
- `DBO_LAYOUT` 的 `lengths` 表示提交顺序，`parent_lengths` 来自 MRV2 切分前的实际父批。先核对长度及重复次数，再逐层检查两个微批与各请求保留区的交集。例如提交 4096、3072，若实际顺序为 3072、4096，则切点 3584 的两侧各保留 128 行。
- `fusion0.json` 记录 A0 的第 0、20、39 层，抽取微批 0 首行和微批 1 末行。额外发送路由权重全零的同一行来隔离共享输出，计算观测合并值减共享值，再同 CPU 解包权重计算的 FP32 参考比较。参考没有模拟所有中间舍入。相对 L2 小于 0.15、余弦大于 0.99 为初步排错阈值，不能替代完整精度评测。Gate 排名分和权重的最大误差阈值均为 0.001。
- AFD `accuracy` 保留 16 个原生对照题，另做每个 A 的两条 4K 题交换顺序、第二题复制两份的检查。两组均要求命中真实答案。原始结果在 `answers*.json`，附加结果在 `slots*.json`。相同输入时在 A0 采样各层首末行，`twin0.json` 保存差异，`TWIN_DIFF` 给出首个采样差异、首个相对 L2 超过 0.1 的非索引项和最终归一化输出差异。采样仅辅助定位，未覆盖行仍可能有误差。计时和校准阶段不运行这些对照。
- `F0.json` 至 `F3.json` 记录真实 F 内核导出的接收量。按各 DP 首批实测的前段和尾段行数计算路由量，空尾段跳过。默认配置下每个 F 对每个 4K 微批应接收 6144 条路由，每个 128 行尾批 192 条。各 F 接收顺序允许不同。`receipts` 每行是代号、逻辑槽、层号、行数、本 F 的路由数。汇总时核对四个 F 处理的是同一组任务，每项合计应为行数乘 6。
- `calibration.json` 只供同签名的强均压测和采集使用。KV 按物理 storage 去重。取 KV 创建前峰值与 KV 驻留峰值减实际 KV 二者较大值，再从每卡 92% 显存上限扣除该值和安全余量。非 Torch 占用来自边界采样，可能漏掉短时峰值。冷启动必须另验。在进入真实压测前发生 OOM，先核对外部占用、KV 规格和日志，避免直接上调预算。
- `summary.json` 的 `input_tps` 取所有 A 的首、末完成时间交集，统计左开右闭区间内已完成的输入 token。先预热 10 批，再以最大请求数的 DP 为准探测约 10 条请求（至少一整批，所有 DP 探测步数相同），默认稳态 120 批。交集少于每 A 100 个满批工作量时增大 `AFD_STEPS` 并重新校准。`including_drain_tps` 含请求提交和输出排空。原生对照运行后可读 `ratio_to_native`。没有完成实机验收前，所有结果都按调试数据处理。

## 出错时

先看首个 `error_A*.txt` 或 `error_F*.txt`，再看 `A.log`、`F.log` 和 `run.log`。汇总缺失时不要手动拼接旧目录。若进程被外部终止，先用 `npu-smi info` 确认两组已退出，再复测。

```bash
R=$(ls -td ../afd_va035_runs/*/ | head -1)
tail -40 "$R/run.log"
grep -Eh 'AFD_UNION_OK|AFD_READY|AFD_A_MODEL_OK|F_LOAD|Error:|Exception:' "$R"/[AF].log | tail -30
```
