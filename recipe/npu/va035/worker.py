# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One torchrun child. All workload inputs are local and tokenized."""

import json
import os
import random
import sys
import threading
import time
import traceback
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial, wraps
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from roles import RANK, ROOT, RUN, memory, save, smoke_exchange, standalone

from afd_plugin.v1.worker.npu.flash_metrics import (
    A_RANKS,
    ASYNC_DEPTH,
    CUT,
    LAYERS,
    MAX_MODEL_LEN,
    PROMPT,
    REPLAY_WINDOW,
    TOTAL_CARDS,
    FlashWorkload,
    check_flashmla_workspace,
    layer_intervals,
    verify_stages,
)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def prompt_4k(tok, rank):
    # Reproducible distinct per-DP documents. Adjust a short appendix only, no
    # truncation of the query, chat markers or multi-byte characters.
    rng = random.Random(41017 + rank)
    archive = ("云杉", "海星", "青松", "水晶", "银杏", "北斗", "红枫", "白鹭")[rank]
    answer = "CADBBDAC"[rank]
    head = (
        f"以下是{archive}档案馆的巡检档案。\n"
        f"首页登记的开柜代号是 {answer}。代号固定不变。\n"
    )
    tail = (
        f"\n记录结束。{archive}档案馆首页登记的开柜代号是什么？只输出那个大写英文字母。"
    )
    areas = [
        "北侧书库",
        "南侧阅览室",
        "东区陈列厅",
        "西区展厅",
        "资料室",
        "地下仓库",
        "修复室",
        "库区走廊",
        "电子阅览区",
        "文献整理室",
        "古籍库",
        "大厅",
    ]
    works = [
        "更换了照明灯，重新核对桌面亮度",
        "检查了门锁和密封条，开关正常",
        "对照入库清单，补充了防潮材料",
        "调整了通风时间，复查了空气湿度",
        "核对馆藏索引，目录已更新",
        "给新到的资料分类，完成登记",
        "按顺序检查架位，未发现错放",
        "更换温度计，记录校准结果",
        "检查墙角和窗台，未见渗水",
        "复核扫描件，页码与原件相符",
        "抽查照明与安防设备，并将结果交给管理员",
        "检查了临时存放的资料，确认封装完好",
    ]
    rows = [
        f"{i:03d} {rng.choice(areas)}，温度{rng.randrange(16, 26)}度，"
        f"湿度{rng.randrange(36, 62)}%。{rng.choice(works)}。"
        for i in range(1, 220)
    ]

    def build(n, extra=""):
        text = head + "\n".join(rows[:n]) + extra + tail
        ids = list(
            tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                thinking=False,
            )
        )
        return text, ids

    lo, hi = 0, len(rows)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(build(mid)[1]) <= 4096:
            lo = mid
        else:
            hi = mid - 1
    text, ids = build(lo)
    if len(ids) < 4096:
        for back in (0, 1, 2):
            appendix = "\n抽查架号："
            left = 4096 - len(build(lo - back, appendix)[1])
            if left < 0:
                continue
            for count in range(max(0, left - 2), left + 4):
                text, ids = build(
                    lo - back,
                    appendix + "".join(" " + chr(97 + i % 26) for i in range(count)),
                )
                if len(ids) == 4096:
                    break
            if len(ids) == 4096:
                break
    check(
        len(ids) == 4096
        and tok.decode(ids[-12:], skip_special_tokens=False).endswith(
            "<｜Assistant｜></think>"
        ),
        f"bad 4K V4.1 template, rank={rank}, size={len(ids)}",
    )
    return text, ids, answer


def choice(tok, rank):
    questions = [
        ("中国的首都是哪座城市？", "广州", "北京", "深圳", "成都", "B"),
        ("Which animal is a mammal?", "Shark", "Eagle", "Frog", "Whale", "D"),
        ("词语“寒冷”的反义词是哪一个？", "炎热", "冰冷", "寒冬", "凉爽", "A"),
        (
            "Which color do you get by mixing blue and yellow paint?",
            "Red",
            "Purple",
            "Green",
            "Black",
            "C",
        ),
        ("下面哪个数是偶数？", "13", "25", "38", "47", "C"),
        (
            "Which planet is known as the Red Planet?",
            "Mars",
            "Venus",
            "Jupiter",
            "Saturn",
            "A",
        ),
        (
            "小雨比小林高，小林比小山高。三人中谁最矮？",
            "小雨",
            "小山",
            "小林",
            "一样高",
            "B",
        ),
        (
            "Yesterday was Monday. What day is tomorrow?",
            "Friday",
            "Tuesday",
            "Sunday",
            "Wednesday",
            "D",
        ),
    ]
    q, *options, answer = questions[rank]
    instruction = (
        "只输出正确选项的大写字母，不加标点或解释。"
        if rank % 2 == 0
        else (
            "Reply with only the uppercase letter of the correct option. "
            "No explanation."
        )
    )
    choice = (
        instruction
        + "\n"
        + q
        + "\n"
        + "\n".join(f"{letter}. {s}" for letter, s in zip("ABCD", options, strict=True))
    )
    ids = list(
        tok.apply_chat_template(
            [{"role": "user", "content": choice}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            thinking=False,
        )
    )
    return {"prompt_token_ids": ids}, answer


def verify_answers(tok, expected, results):
    rows = []
    for answer, result in zip(expected, results, strict=True):
        ids = list(result.outputs[0].token_ids)
        check(
            result.finished and len(ids) == 1 and not result.num_cached_tokens,
            "Expected one uncached output token",
        )
        target = tok.encode(answer, add_special_tokens=False)
        check(len(target) == 1, "Target must be a single token")
        rows.append(
            dict(
                expected=answer,
                expected_id=int(target[0]),
                actual=tok.decode(ids).strip(),
                token=int(ids[0]),
            )
        )
    return rows


def options(native, force, workload: FlashWorkload):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    kv = int(os.environ["AFD_KV_BYTES"])
    opts = dict(
        model=str(ROOT),
        tokenizer=str(ROOT),
        load_format="safetensors",
        dtype="bfloat16",
        quantization="deepseek_v4_fp8",
        tokenizer_mode="deepseek_v41",
        skip_tokenizer_init=False,
        language_model_only=True,
        generation_config="vllm",
        seed=20261216,
        distributed_executor_backend="external_launcher",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=TOTAL_CARDS if native else A_RANKS,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        enable_eplb=native,
        expert_placement_strategy="linear",
        eplb_config=dict(
            num_redundant_experts=32 if native else 0,
            window_size=3,
            step_interval=1000000,
            communicator="torch_gloo",
        ),
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=workload.mbt,
        max_num_seqs=workload.slots,
        block_size=128,
        gpu_memory_utilization=0.92,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        async_scheduling=True,
        async_scheduling_depth=ASYNC_DEPTH,
        swa_bounded_replay=True,
        moe_backend="deep_gemm_mega_moe",
        sparse_indexer_topk_backend="deep_select",
        attention_backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41,
        additional_config={"enable_force_eplb": force, "force_eplb_peak_to_mean": 1.0},
    )
    # Allocation geometry stays identical on all ranks. Limit the scheduler
    # itself so a continuously queued short rank cannot refill up to MBT.
    scheduled = workload.lengths[RANK] * workload.batches[RANK]
    if scheduled < workload.mbt:
        opts["max_num_scheduled_tokens"] = scheduled
    if not native:
        opts.update(
            worker_cls="afd_plugin.v1.worker.npu.flash035.FlashAttentionWorker",
            kv_cache_memory_bytes=kv,
            dbo_prefill_token_threshold=8,
            dbo_decode_token_threshold=2,
        )
    return opts


def measured(
    llm, runner, requests, sp, group, workload, *, schedule=False, timing=False
):
    """One pair of NPU markers around all child forwards of each MRV2 call."""
    length, batch = workload.lengths[RANK], workload.batches[RANK]
    tokens = length * batch
    engine = llm.llm_engine
    core = engine.engine_core.engine_core
    language = runner.model.language_model
    connector = getattr(runner, "connector", None)
    pairs = []
    completed = []
    schedules = []
    step = engine.step
    execute = runner.execute_model
    dispatch = core.scheduler.schedule
    active = None

    @wraps(step)
    def collect(*args, **kwargs):
        outputs = step(*args, **kwargs)
        now = time.monotonic_ns()
        completed.extend(now for item in outputs if item.finished)
        return outputs

    @wraps(dispatch)
    def record_schedule(*args, **kwargs):
        running = [str(r.request_id) for r in core.scheduler.running]
        queued = len(core.batch_queue)
        result = dispatch(*args, **kwargs)
        schedules.append(
            dict(
                running_before=running,
                queue_before=queued,
                scheduled=dict(result.num_scheduled_tokens),
            )
        )
        return result

    @wraps(execute)
    def record_call(scheduler_output, *args, **kwargs):
        nonlocal active
        out = scheduler_output
        dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        active = dict(
            tokens=0 if dummy else int(out.total_num_scheduled_tokens),
            rows=[],
            start=torch.npu.Event(enable_timing=True),
            end=torch.npu.Event(enable_timing=True),
        )
        try:
            return execute(out, *args, **kwargs)
        finally:
            if active["rows"]:
                pairs.append(active)
            active = None

    def mark(layer, module, args, output=None):
        if not active["tokens"]:
            return
        event = torch.npu.Event(enable_timing=True)
        event.record()
        rows = int(args[1].shape[0]) if layer in (0, CUT) else 0
        active["marks"].setdefault(layer, []).append((event, rows))

    def begin(module, args, kwargs):
        if not active["rows"]:
            active["start"].record()
            if timing:
                active["marks"] = {}
        positions = kwargs["positions"] if "positions" in kwargs else args[1]
        active["rows"].append(int(positions.shape[-1]))

    def end(module, args, output):
        # The two real microbatches run in order on the same compute stream.
        if connector is None or len(active["rows"]) == 2 or not active["tokens"]:
            active["end"].record()

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "step", collect))
        stack.enter_context(patch.object(runner, "execute_model", record_call))
        if schedule:
            stack.enter_context(
                patch.object(core.scheduler, "schedule", record_schedule)
            )
        stack.callback(
            language.register_forward_pre_hook(begin, with_kwargs=True).remove
        )
        stack.callback(language.register_forward_hook(end).remove)
        if timing:
            backbone = language.model
            check(
                len(backbone.layers) == LAYERS and backbone.decoder_replay_start == CUT,
                "Unexpected Flash replay boundary",
            )
            for i in (0, CUT):
                stack.callback(
                    backbone.layers[i]
                    .register_forward_pre_hook(partial(mark, i))
                    .remove
                )
            for i in (CUT - 1, LAYERS - 1):
                stack.callback(
                    backbone.layers[i].register_forward_hook(partial(mark, i)).remove
                )
        torch.npu.synchronize()
        dist.barrier(group=group)
        first_task = connector.dispatched if connector else 0
        t0 = time.monotonic_ns()
        results = llm.generate(requests, sp, use_tqdm=False)
        torch.npu.synchronize()
        t1 = time.monotonic_ns()
    check(
        len(completed) == len(results) == len(requests)
        and all(
            len(q.prompt_token_ids) == length
            and not q.num_cached_tokens
            and len(q.outputs[0].token_ids) == 1
            for q in results
        ),
        "Invalid completion count",
    )
    last = real = None
    calls = []
    for pair in pairs:
        start = pair.pop("start")
        stop = pair.pop("end")
        pair.update(
            ms=start.elapsed_time(stop),
            gap=last.elapsed_time(start) if last is not None else None,
            real_gap=real.elapsed_time(start)
            if real is not None and pair["tokens"]
            else None,
        )
        if timing:
            markers = pair.pop("marks")
            if pair["tokens"]:
                offsets = {
                    i: [(start.elapsed_time(event), rows) for event, rows in events]
                    for i, events in markers.items()
                }
                pair["layers"] = layer_intervals(pair["ms"], offsets, len(pair["rows"]))
                check(
                    pair["layers"]["front_rows"] == pair["tokens"], "Missing front rows"
                )
                if connector is not None:
                    check(
                        pair["layers"]["replay_rows"] == batch * REPLAY_WINDOW,
                        "Missing DBO replay rows",
                    )
        calls.append(pair)
        last = stop
        if pair["tokens"]:
            real = stop
            expected = [tokens] if connector is None else [tokens // 2] * 2
            check(
                pair["rows"] == expected and pair["tokens"] == sum(expected),
                f"Actual batch {pair}",
            )
    check(
        sum(c["tokens"] for c in calls) == len(requests) * length, "Real token mismatch"
    )
    return dict(
        input_len=length,
        batch_size=batch,
        first_task=first_task,
        end_task=connector.dispatched if connector else 0,
        start_ns=t0,
        end_ns=t1,
        completed_ns=completed,
        calls=calls,
        schedules=schedules,
    )


def observe_path(stack):
    import deep_gemm
    import deep_select
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id
    from vllm_ascend.attention.dsa_v41_flashmla import AscendDSAV41FlashMLAImpl
    from vllm_ascend.third_party import flashmla

    stats = Counter()

    def watch(owner, name):
        original = getattr(owner, name)

        @wraps(original)
        def count(*args, **kwargs):
            if name == "prefill":
                stage = dbo_current_ubatch_id()
                check_flashmla_workspace(kwargs["indices"], kwargs["kv"], stage)
                stats[f"workspace_s{stage}"] += 1
            value = original(*args, **kwargs)
            stats[name] += 1
            if name.endswith("_mqa_logits"):
                stats["mqa"] += 1
            if name == "_project_prefill_qkv" and value is not None:
                stats["packed_qkv"] += 1
            if name == "_can_project_c2" and value:
                stats["packed_c2"] += 1
            return value

        stack.enter_context(patch.object(owner, name, count))

    watch(flashmla, "prefill")
    watch(deep_select, "topk")
    for op in (
        "mega_mhc",
        "bf16_mega_gate",
        "fp8_fp4_mqa_logits",
        "fp8_fp4_paged_mqa_logits",
        "fp8_fp4_paged_sparse_mqa_logits",
    ):
        watch(deep_gemm, op)
    watch(AscendDSAV41FlashMLAImpl, "_project_prefill_qkv")
    watch(AscendDSAV41FlashMLAImpl, "_can_project_c2")
    return stats


def checked_generate(llm, runner, prompts, sp, report):
    """Observe the real parent order before MRV2 slices this single prefill."""
    conn = runner.connector
    ubatches = runner.ubatch_runner
    prepare = ubatches.prepare
    parents = []
    submitted = [len(q["prompt_token_ids"]) for q in prompts]

    @wraps(prepare)
    def capture(input_batch, *args, **kwargs):
        if not input_batch.is_dummy:
            parents.append(
                input_batch.num_scheduled_tokens[: input_batch.num_reqs].tolist()
            )
        return prepare(input_batch, *args, **kwargs)

    trace = []
    with patch.object(ubatches, "prepare", capture), patch.object(conn, "trace", trace):
        results = llm.generate(prompts, sp, use_tqdm=False)
    check(len(parents) == 1, f"Expected one DBO prefill for {submitted}, got {parents}")
    layout = verify_stages(trace, submitted, parent_lengths=parents[0])
    report["stages"].append(layout)
    print("DBO_LAYOUT", RANK, layout, flush=True)
    return results


def compare_slots(llm, runner, requests, expected, sp, tok):
    """Keep the original answer set intact. Swap slots, then repeat the second input."""
    swapped = llm.generate(requests[::-1], sp, use_tqdm=False)
    pairs = [dict(requests[1]), dict(requests[1])]
    if RANK == 0:
        from audit import TwinAudit

        audit = TwinAudit()
        twins = audit.generate(runner, llm, pairs, sp)
        summary = audit.compare()
        save(RUN / "twin_summary.json", summary)
        print("TWIN_DIFF", summary, flush=True)
    else:
        twins = llm.generate(pairs, sp, use_tqdm=False)
    checks = dict(
        swapped=verify_answers(tok, expected[::-1], swapped),
        twins=verify_answers(tok, [expected[1]] * 2, twins),
    )
    save(RUN / f"slots{RANK}.json", checks)
    print(
        "SLOT_CHECK",
        RANK,
        {k: [a["token"] for a in v] for k, v in checks.items()},
        flush=True,
    )
    return checks


@contextmanager
def startup_smoke(result):
    """Run before vLLM profiling can submit its first dummy DG ticket."""
    from afd_plugin.v1.worker.npu.flash035 import FlashRunner

    load = FlashRunner.load_model

    @wraps(load)
    def load_and_check(runner, *args, **kwargs):
        value = load(runner, *args, **kwargs)
        conn = runner.connector
        with (
            torch.inference_mode(),
            torch.random.fork_rng(devices=[RANK], device_type="npu"),
            patch.object(conn, "force_eplb_ids", None),
        ):
            result.update(smoke_exchange(conn))
        return value

    with patch.object(FlashRunner, "load_model", load_and_check):
        yield


def native_urma_setup(stack):
    """Scope the alternate runtime to VA035 DeepGemmExperts construction."""
    import afd_deep_gemm as dg
    from afd_deep_gemm.mega.native_urma import UrmaSymmBuffer
    from vllm_ascend.ops.fused_moe import deepgemm_mega_moe as moe

    load_image = moe.load_deepgemm

    def load_runtime():
        # Let VA select the local NPU before loading image DG. Its cold
        # compile toggles runtime._C dry-run, so that must match the kernel.
        image = load_image()
        return SimpleNamespace(
            _C=dg._C,
            SymmBuffer=UrmaSymmBuffer,
            fp8_fp4_mega_moe=dg.fp8_fp4_mega_moe,
            transform_weights_for_mega_moe=image.transform_weights_for_mega_moe,
            bf16_mega_gate=image.bf16_mega_gate,
        )

    stack.enter_context(patch.object(moe, "load_deepgemm", load_runtime))


def native_urma_launches():
    from vllm.distributed import get_ep_group

    buffers = getattr(get_ep_group(), "_deepgemm_mega_moe_buffers", {})
    handles = {id(buf.handle): buf.handle for buf in buffers.values()}
    return sum(handle.urma_launches for handle in handles.values())


def run(mode, workload: FlashWorkload, abort: threading.Event):
    from vllm import LLM
    from vllm.distributed.parallel_state import get_dp_group
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.utils import use_deepselect_indexer

    native = mode.startswith("native-")
    accuracy = mode.endswith("accuracy")
    width = TOTAL_CARDS if native else A_RANKS
    check(torch.npu.device_count() == width, "NPU mask mismatch")
    urma = native and os.environ.get("NATIVE_DG_COMBINE_TRANSPORT") == "urma"
    opts = options(native, not accuracy, workload)
    batch = workload.batches[RANK]
    length = workload.lengths[RANK]
    if RANK == 0:
        save(RUN / "requested.json", opts)
    smoke_result = {}
    with ExitStack() as setup:
        if urma:
            native_urma_setup(setup)
        if mode == "full":
            setup.enter_context(startup_smoke(smoke_result))
        llm = LLM(**opts)
    engine = llm.llm_engine
    cfg = engine.vllm_config
    p = cfg.parallel_config
    sc = cfg.scheduler_config
    core = engine.engine_core.engine_core
    runner = core.model_executor.driver_worker.worker.model_runner
    group = get_dp_group().cpu_group
    force = get_ascend_config().enable_force_eplb
    conn = None if native else runner.connector
    if conn is not None:
        conn.abort = abort
    effective = dict(
        rank=RANK,
        dp=p.data_parallel_size,
        dp_rank=p.data_parallel_rank,
        device=torch.npu.current_device(),
        dbo=p.enable_dbo,
        depth=core.batch_queue_size,
        slots=core.scheduler.max_num_active_reqs,
        mbt=sc.max_num_batched_tokens,
        budget=core.scheduler.max_num_scheduled_tokens,
        max_model_len=cfg.model_config.max_model_len,
        async_scheduling=sc.async_scheduling,
        chunked=sc.enable_chunked_prefill,
        thresholds=[p.dbo_prefill_token_threshold, p.dbo_decode_token_threshold],
        bounded=cfg.cache_config.swa_bounded_replay,
        force=force,
        engram=cfg.engram_config.dp_shared_memory,
        backend=cfg.kernel_config.moe_backend,
        indexer=cfg.kernel_config.sparse_indexer_topk_backend,
        deepselect_eligible=use_deepselect_indexer(cfg),
        attention=str(cfg.attention_config.backend),
        redundant=p.eplb_config.num_redundant_experts,
        runner=type(runner).__name__,
        connector=type(conn).__name__,
        kv=cfg.cache_config.kv_cache_memory_bytes,
    )
    save(RUN / f"effective{RANK}.json", effective)
    check(
        effective["deepselect_eligible"],
        f"VA rejected MQA + DeepSelect despite the requested backend: {effective}",
    )
    check(
        p.data_parallel_size == width
        and p.data_parallel_rank == RANK == torch.npu.current_device()
        and sc.async_scheduling
        and core.batch_queue_size == 2
        and force == (not accuracy)
        and not cfg.cache_config.enable_prefix_caching
        and effective["bounded"]
        and effective["engram"]
        and effective["mbt"] == workload.mbt
        and effective["budget"] == batch * length
        and effective["slots"] == opts["max_num_seqs"]
        and effective["max_model_len"] == MAX_MODEL_LEN
        and effective["chunked"] == opts["enable_chunked_prefill"]
        and p.enable_eplb == native
        and effective["backend"] == "deep_gemm_mega_moe"
        and effective["indexer"] == "deep_select"
        and effective["attention"].endswith("FLASHMLA_MEGA_ATTN_DSV41"),
        f"Unexpected settings {effective}",
    )
    if conn:
        check(
            p.enable_dbo
            and p.num_ubatches == 2
            and effective["thresholds"] == [8, 2]
            and (conn.force_eplb_ids is not None) == force
            and effective["kv"] == opts["kv_cache_memory_bytes"]
            and conn.capacity == (workload.mbt + 1) // 2,
            "DBO, force, capacity or KV differs",
        )
        # InprocClient.dp_engines_running() is local False. Keep the actual
        # DP group for startup/teardown, disable only engine idle alignment.
        engine.dp_group = None
    report = dict(rank=RANK, config=effective)
    if conn:
        report["startup_memory"] = memory(runner.physical_kv_bytes, runner.cold_peak)
    if mode == "full":
        report["smoke"] = smoke_result
        accuracy_report = dict(rank=RANK, routing="real")
        # Only the connector substitutes expert IDs on this AFD path. Keep
        # all weights, slots and ticket generations live across phases.
        with patch.object(conn, "force_eplb_ids", None):
            exercise(
                "accuracy",
                FlashWorkload.parse({}, native=False),
                llm,
                runner,
                accuracy_report,
                prefix="accuracy_path",
            )
            torch.npu.synchronize()
        check(conn.force_eplb_ids is not None, "Calibration requires balanced routing")
        report["accuracy"] = accuracy_report
        dist.barrier(group=group)
        mode = "calibrate"
    before = native_urma_launches() if urma else 0
    requests, sp = exercise(mode, workload, llm, runner, report)
    if urma:
        launches = native_urma_launches() - before
        check(launches >= LAYERS, f"Native URMA did not cover one forward ({launches})")
        report["native_urma_launches"] = launches
    if mode in ("calibrate", "benchmark", "native-benchmark", "profile"):
        warm = 3 if mode == "profile" else 10
        llm.generate(requests * warm, sp, use_tqdm=False)
        if mode == "profile":
            report["profile"] = measured(llm, runner, requests * 3, sp, group, workload)
        else:
            # Use the same number of iterations on every DP, including native
            # ranks that must participate in each other's expert collectives.
            probe_steps = max(1, 10 // max(workload.batches))
            report["probe"] = measured(
                llm,
                runner,
                requests * probe_steps,
                sp,
                group,
                workload,
                schedule=True,
            )
            if mode.endswith("benchmark"):
                report["steady"] = measured(
                    llm,
                    runner,
                    requests * int(os.environ["AFD_STEPS"]),
                    sp,
                    group,
                    workload,
                    timing=os.environ.get("AFD_DG_LAYER_TIMING") == "1",
                )
    torch.npu.synchronize()
    if conn:
        report["memory"] = memory(runner.physical_kv_bytes, runner.cold_peak)
        report["memory"]["resident_peak"] = max(
            report["memory"]["resident_peak"], report["startup_memory"]["resident_peak"]
        )
        report["sent"] = conn.dispatched
        report["received"] = conn.combined
        save(RUN / f"A{RANK}.pre_drain.json", report)
        conn.close()
    else:
        report["memory"] = memory()
    save(RUN / f"A{RANK}.json", report)
    dist.barrier(group=group)
    engine.engine_core.shutdown()


def exercise(mode, workload, llm, runner, report, *, prefix="path"):
    """Validate one prefill shape and optionally audit the original answers."""
    from vllm import SamplingParams

    native = mode.startswith("native-")
    accuracy = mode.endswith("accuracy")
    cfg = llm.llm_engine.vllm_config
    conn = None if native else runner.connector
    batch, length = workload.batches[RANK], workload.lengths[RANK]
    stages = 1 if native else 2
    tok = llm.get_tokenizer()
    # Cycle through the original eight templates for large performance batches.
    # The accuracy path always retains its exact 4K inputs and answer mapping.
    offset = sum(workload.batches[:RANK])
    items = [
        prompt_4k(tok, (offset + i) % TOTAL_CARDS)
        for i in range(min(TOTAL_CARDS, batch))
    ]
    repeats = (length + PROMPT - 1) // PROMPT
    requests = [
        {"prompt_token_ids": (items[i % len(items)][1] * repeats)[:length]}
        for i in range(batch)
    ]
    sp = SamplingParams(max_tokens=1, temperature=0, skip_special_tokens=False)
    if not native:
        report["stages"] = []
    with ExitStack() as stack:
        counts = observe_path(stack)
        if conn and accuracy and RANK == 0:
            from audit import FusionAudit

            conn.audit = FusionAudit()
        out = (
            checked_generate(llm, runner, requests, sp, report)
            if conn
            else llm.generate(requests, sp, use_tqdm=False)
        )
        report["path"] = dict(counts)
        save(RUN / f"{prefix}{RANK}.json", report["path"])
        # Count actual microbatches, not requests. A stage with no retained
        # suffix skips the last 20 layers and still hands off to its peer.
        layers = (
            [LAYERS if tail else CUT for tail in report["stages"][0]["tails"]]
            if conn
            else [LAYERS]
        )
        if length >= PROMPT and all(n == LAYERS for n in layers):
            sources = len(cfg.model_config.hf_text_config.index_source_layer_ids)
            check(
                counts["mqa"] >= stages * sources
                and counts["topk"] >= stages * (sources + 1),
                f"Missing MQA + DeepSelect calls for {batch} x {length}: {counts}",
            )
        check(
            counts["prefill"] >= sum(layers)
            and counts["packed_qkv"]
            and counts["packed_c2"],
            f"Missing FlashMLA or packed QKV/C2 calls: {counts}",
        )
        check(counts["mega_mhc"] > 0, f"Missing MegaMHC: {counts}")
        check(
            all(counts[f"workspace_s{s}"] >= n for s, n in enumerate(layers)),
            f"Incomplete per-stage FlashMLA workspace checks: {counts}",
        )
        check(
            not conn or counts["bf16_mega_gate"] == sum(layers),
            f"Unexpected AFD MegaGate calls: {counts}",
        )
    if accuracy:
        answers = verify_answers(tok, [item[2] for item in items], out)
        audit = conn.audit if conn else None
        if conn:
            conn.audit = None
        choices = [choice(tok, batch * RANK + i) for i in range(batch)]
        short = llm.generate([q[0] for q in choices], sp, use_tqdm=False)
        report["answers"] = answers
        report["choices"] = verify_answers(tok, [q[1] for q in choices], short)
        save(RUN / f"answers{RANK}.json", dict(long=answers, short=report["choices"]))
        if conn:
            report["slots"] = compare_slots(
                llm, runner, requests, [item[2] for item in items], sp, tok
            )
        if audit is not None:
            report["fusion"] = audit.verify(conn)
    if mode == "accuracy" or (
        mode == "calibrate" and workload == FlashWorkload.parse({}, native=False)
    ):
        for sizes in ([4096], [4096, 3072]):
            prompts = [
                {"prompt_token_ids": q["prompt_token_ids"][:n]}
                for n, q in zip(sizes, requests, strict=False)
            ]
            results = checked_generate(llm, runner, prompts, sp, report)
            check(len(results) == len(sizes), "Incomplete replay check")
            if accuracy and len(sizes) == 1:
                answer = tok.decode(results[0].outputs[0].token_ids).strip()
                check(answer == items[0][2], f"Empty-tail answer {answer}")
        # Different DP workloads with no intermediate group synchronization.
        check(
            len(llm.generate(requests[:1] * (1 + RANK), sp, use_tqdm=False))
            == RANK + 1,
            "DP drain",
        )
    return requests, sp


@contextmanager
def monitor_worker(role, native):
    """Detect peer failure even when the store owner or a torchrun agent dies."""
    abort = threading.Event()
    if native:
        yield abort
        return
    path = RUN / f"heartbeat_{role}{RANK}.json"
    stop = threading.Event()

    def pulse():
        while not stop.wait(1.0):
            try:
                if (RUN / "abort").exists():
                    abort.set()
                    return
                save(path, time.monotonic())
            except OSError:
                abort.set()
                return

    save(path, time.monotonic())
    thread = threading.Thread(target=pulse, name="afd-heartbeat", daemon=True)
    thread.start()
    try:
        yield abort
        if abort.is_set():
            raise RuntimeError("VA035 group aborted")
    finally:
        stop.set()
        thread.join()
    save(path, None)


if __name__ == "__main__":
    role, mode = sys.argv[1:]
    shape = json.loads((RUN / "preflight.json").read_text())["shape"]
    workload = FlashWorkload(
        shape["mbt"], tuple(shape["lengths"]), tuple(shape["batches"])
    )
    try:
        with monitor_worker(role, mode.startswith("native-")) as abort:
            if role == "F" or mode == "smoke":
                with torch.inference_mode():
                    standalone(
                        role, mode == "smoke", workload, abort, full=mode == "full"
                    )
            else:
                run(mode, workload, abort)
    except BaseException:
        error = RUN / f"error_{role}{RANK}.txt"
        pending = error.with_suffix(".tmp")
        pending.write_text(traceback.format_exc())
        pending.replace(error)
        raise
