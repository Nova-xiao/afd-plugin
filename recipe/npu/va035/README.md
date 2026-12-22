# A5 单机 Flash 1017 离线调测

这是待实机验证的 VA035 专用分支。运行前核对[镜像和构建依赖](../../../docs/installation.md#va035-offline-flash-experiment)以及[环境变量](../../../docs/configuration.md#va035-offline-flash-experiment)。
A 使用 NPU 0–3，DP4、TP1、PCP1、DCP1。F 使用 NPU 4–7，静态 EP4，每层每卡 96 个路由专家。两组均为 PP1。仅运行文本 prefill，真实权重和 tokenizer，关闭 APC，输出一个 token。不要从通用服务入口启动。

## 准备

在联网机器上可用下列命令从个人 fork 重建单分支 bundle。已下载 bundle 时可跳过此步。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch -b feat/va035-dsv41-a5 \
  https://github.com/lqy16/afd-plugin.git afd-export
git -C afd-export bundle create ../afd-va035.bundle refs/heads/feat/va035-dsv41-a5
sha256sum afd-va035.bundle > afd-va035.bundle.sha256
```

将两个文件按二进制传到宿主机与容器同路径挂载的工作目录。进入该目录，将 CONTAINER 设为目标容器名后执行下列命令。历史 LFS 数据集与本次测试无关。无需把任何数据集下载到 A5。

```bash
sha256sum -c afd-va035.bundle.sha256
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch -b feat/va035-dsv41-a5 afd-va035.bundle afd-va035
cd afd-va035
git rev-parse HEAD
export CONTAINER=vllm035_dsv41
export MODEL_PATH=/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1
bash afd_va035_offline.sh build && bash afd_va035_offline.sh check
```

脚本在宿主机调用 `docker exec`。编译只在此 checkout 重建 AFD 自有 OPP 和 Mega 绑定，复用容器内的依赖。没有全局 pip 安装。已有构建产物若需留存，请使用独立 checkout。缺少 pybind11 时，可将`pybind11-2.13.6-py3-none-any.whl` 放在仓库上一层。脚本会核对哈希并离线安装到当次构建目录。沿用默认 HCCL 拓扑及自动端口，不需要额外定义 shell 函数。

如果同一容器中已编好 `afd_plugin_mega_C`，仅自定义算子包构建失败，修复后可在原目录执行
`bash afd_va035_offline.sh opp && bash afd_va035_offline.sh check`。这会复用当前 Python 版本的绑定并重新生成 OPP 工程。
当绑定源码、共享接口或容器环境有变时，重新执行完整的 `build`。

## 4K 请求与 DeepSelect

Flash 1017 的 C1 索引候选覆盖 `2048 × 8 = 16384` 个 token。VA 9191355f 在
`max_model_len` 小于该值时会禁用 MQA + DeepSelect，即使后端配置仍显示 `deep_select`。
两组都设 `max_model_len=16384` 并开启 chunked prefill，以满足 vLLM 对上下文上限和调度预算的校验。
默认原生每个 DP 的预算为 4096，AFD 每个 A 的预算为 8192。两条 4K 请求能在同一步调度，
AFD 的 DBO 再拆成两个 4096 行的微批。实测时仍检查实际行数。旧配置的原生结果和 KV 校准需重新生成。

## 调整 MBT 和 DP 负载

在宿主机设置[实验参数](../../../docs/configuration.md#va035-offline-flash-experiment)。不传参数沿用原来的 4K 满批配置。
每组 AFD 参数先执行 `calibrate`，再带相同参数执行 `benchmark` 或 `profile`。参数会写入校准签名。仅改实验参数无需重新编译算子。
下面每个括号内的环境变量只对本组命令生效。先清除旧设置，避免前一次实验的参数串入下一次。

### 固定 Native，增大 AFD 的 MBT

```bash
unset AFD_MBT NATIVE_MBT INPUT_LEN DP_INPUT_LENS DP_BATCH_SIZES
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
大预算会增加通信窗口和工作区占用，以实机校准与冷启动检查为准。比较吞吐时查看 `input_tps`，同时记录每步处理量和 `dp_latency`。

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

下例固定请求长度，只修改各 DP 每步的请求数。两组每步合计均为 10 条 4K 请求。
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

- `preflight.json` 的 `shape` 和 `summary.json` 的 `workload` 给出 MBT、各 DP 请求长度和请求数。`effective0.json` 等文件记录各 rank 实际的 `mbt`、`budget` 和 `slots`。
- `A*.json` 的 `probe.schedules` 和 `steady.calls` 可核对调度结果、输入行数与微批划分。若实际批次偏离目标，测量会失败。
- `dp_completed_tokens` 给出公共稳态窗口内各 DP 完成的输入 token 数。`input_tps` 用这些 token 的总和除以窗口秒数。`including_drain_tps` 使用全部请求和完整墙钟时间。
- 仅在各自负载均匀、输入长度一致且公共环境匹配时自动关联最近一次 Native 结果。`native_workload` 给出关联的配置。负载偏斜时分别读取两份 `summary.json` 比较，注意各 DP 的排空时间。
- 若公共稳态窗口不足每个 DP 各 100 批，增大 `AFD_STEPS` 后重新校准并测试。一次只保存最新的校准记录。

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
| `smoke` | 4A4F 加载第一层真实专家，重复同一 128 行输入，核验输出有限、非零、可复现，观察排空和退出。建议连跑两次 |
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
- VA035 的 A/F 联合通信域用 `get_hccl_comm_name(init_comm=True)` 初始化，省去单元素预热 AllReduce。MTE 数据仍通过 HCCL 注册的设备窗口传输。联合域的启动和退出同步使用同一个 TCPStore，正常推理循环不增加同步点。可在 `A.log` 搜索 `AFD_UNION_OK`，其中 `comm`、`mte`、`drain` 分别表示八个进程均已取得通信域、完成窗口初始化、完成设备排空。最终仍以启动器的 `PASS` 为准。
- `effective0.json` 记录生效配置。VA 原生配置阶段不启用双微批，专用 Worker 在分配工作区之前启用，创建两个微批。A 先装载语言模型和共享专家，F 只加载 MXFP4 分片。F 就绪后 A 才能做早期试跑。
- `A0.json` 至 `A3.json` 记录路径、微批行数、调度、NPU 耗时和墙钟完成时间。单条 4K 应拆成 2048+2048 行，尾部 0+128 行。两条 4K 应拆成 4096+4096 行，尾部 128+128 行。异步调度下对照 `probe.schedules` 中的在途请求和分配量。计时覆盖第一个微批进入语言模型至最后一个微批退出。每步不加跨 DP 屏障。
- `DBO_LAYOUT` 的 `lengths` 表示提交顺序，`parent_lengths` 来自 MRV2 切分前的实际父批。先核对长度及重复次数，再逐层检查两个微批与各请求保留区的交集。例如提交 4096、3072，若实际顺序为 3072、4096，则切点 3584 的两侧各保留 128 行。
- `fusion0.json` 记录 A0 的第 0、20、39 层，抽取微批 0 首行和微批 1 末行。额外发送路由权重全零的同一行来隔离共享输出，计算观测合并值减共享值，再同 CPU 解包权重计算的 FP32 参考比较。参考没有模拟所有中间舍入。相对 L2 小于 0.15、余弦大于 0.99 为初步排错阈值，不能替代完整精度评测。Gate 排名分和权重的最大误差阈值均为 0.001。
- AFD `accuracy` 保留 16 个原生对照题，另做每个 A 的两条 4K 题交换顺序、第二题复制两份的检查。两组均要求命中真实答案。原始结果在 `answers*.json`，附加结果在 `slots*.json`。相同输入时在 A0 采样各层首末行，`twin0.json` 保存差异，`TWIN_DIFF` 给出首个采样差异、首个相对 L2 超过 0.1 的非索引项和最终归一化输出差异。采样仅辅助定位，未覆盖行仍可能有误差。计时和校准阶段不运行这些对照。
- `F0.json` 至 `F3.json` 记录真实 F 内核导出的接收量。按各 DP 首批实测的前段和尾段行数计算路由量，空尾段跳过。默认配置下每个 F 对每个 4K 微批应接收 6144 条路由，每个 128 行尾批 192 条。各 F 接收顺序允许不同。结束时 A0 用少量单行任务收回提前投递的 F 内核，计时和有效请求排除这些任务。
- `calibration.json` 只供同签名的强均压测和采集使用。KV 按物理 storage 去重。取 KV 创建前峰值与 KV 驻留峰值减实际 KV 二者较大值，再从每卡 92% 显存上限扣除该值和安全余量。非 Torch 占用来自边界采样，可能漏掉短时峰值。冷启动必须另验。在进入真实压测前发生 OOM，先核对外部占用、KV 规格和日志，避免直接上调预算。
- `summary.json` 的 `input_tps` 取所有 A 的首、末完成时间交集，统计左开右闭区间内已完成的输入 token。先预热 10 批，再以最大请求数的 DP 为准探测约 10 条请求（至少一整批，所有 DP 探测步数相同），默认稳态 120 批。交集少于每 A 100 个满批工作量时增大 `AFD_STEPS` 并重新校准。`including_drain_tps` 含请求提交和输出排空。原生对照运行后可读 `ratio_to_native`。没有完成实机验收前，所有结果都按调试数据处理。

## 出错时

先看首个 `error_A*.txt` 或 `error_F*.txt`，再看 `A.log`、`F.log` 和 `run.log`。汇总缺失时不要手动拼接旧目录。若进程被外部终止，先用 `npu-smi info` 确认两组已退出，再复测。

```bash
R=$(ls -td ../afd_va035_runs/*/ | head -1)
tail -40 "$R/run.log"
grep -Eh 'AFD_UNION_OK|AFD_READY|AFD_A_MODEL_OK|F_LOAD|Error:|Exception:' "$R"/[AF].log | tail -30
```
