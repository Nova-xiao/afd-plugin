# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Single-host role supervisor, calibration manifest and acceptance report."""

import csv
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from afd_plugin.v1.worker.npu.flash_metrics import (
    A_RANKS,
    DG_MERGE_CAPACITY,
    GIB,
    MAX_MODEL_LEN,
    MIN_STEPS,
    PROMPT,
    TOTAL_CARDS,
    FlashWorkload,
    check_dg_drain,
    check_forced_load,
    dg_merge_stats,
    layer_timing_stats,
    physical_budget,
    throughput,
)
from csrc.npu.deep_gemm.ffn_profile import PipelineReport, add_worker
from csrc.npu.deep_gemm.port_flits import summarize_flits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = Path(os.environ["AFD_RUN"]).resolve()
MODEL = Path(os.environ["MODEL_PATH"])
BUDGET = RUN.parent / "calibration.json"
INITIAL = int(os.environ["AFD_INITIAL_GIB"]) * GIB
MARGIN = int(os.environ["AFD_MARGIN_GIB"]) * GIB
STEPS = int(os.environ["AFD_STEPS"])
TIMEOUT = 3600
WORKER_START_SECONDS = 300
HEARTBEAT_TIMEOUT_SECONDS = 60
ABORT_GRACE_SECONDS = 2


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = RUN / (path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def preflight(native):
    # Preserve the fixed smoke geometry and original accuracy questions.
    fixed = sys.argv[1] == "smoke" or sys.argv[1].endswith("accuracy")
    env = {} if fixed else os.environ
    workload = FlashWorkload.parse(env, native=native)
    if sys.argv[1] == "full":
        check(
            all(
                n * b >= 2 * PROMPT
                for n, b in zip(workload.lengths, workload.batches, strict=True)
            ),
            "full needs 8192 scheduled tokens per DP to fit both accuracy prompts. "
            "Run smoke, accuracy and calibrate separately for smaller budgets.",
        )
    print("WORKLOAD", asdict(workload), flush=True)
    import torch
    import torch_npu
    import deep_gemm  # isort: skip
    import vllm
    import vllm_ascend

    manifest = read(Path("/usr/share/vllm-ascend/build-info.json"))["components"]
    check(
        manifest["vllm_ascend"]["commit_sha"]
        == "9191355fcfe9d1c876b52c290932037c56ccbc44"
        and manifest["vllm"]["commit_sha"]
        == "4cc0dd4cb95e7cbe783e2532778520cfda95b914",
        "Wrong image commits",
    )
    check(
        Path(os.environ["ASCEND_HOME_PATH"]).resolve().name == "cann-9.3.0.P253",
        "Wrong CANN",
    )
    check(
        torch.__version__ == "2.13.0+cpu"
        and torch_npu.__version__ == "2.13.0.post1+dev20261216"
        and version("vllm").startswith("0.35.0")
        and "9191355f" in version("vllm-ascend")
        and "fd5d22d" in version("deep-gemm-ascend"),
        "Incorrect runtime versions",
    )
    check(torch.npu.device_count() == TOTAL_CARDS, "Expected eight visible NPUs")
    for module, folder in ((vllm, "vllm"), (vllm_ascend, "vllm-ascend")):
        check(
            Path(module.__file__)
            .resolve()
            .is_relative_to(Path("/vllm-workspace") / folder),
            f"Unexpected import {module.__file__}",
        )
    check(
        all(
            callable(getattr(deep_gemm, k, None))
            for k in ("mega_mhc", "bf16_mega_gate")
        ),
        "DeepGEMM missing",
    )
    native_transport = os.environ.get("NATIVE_DG_COMBINE_TRANSPORT", "mte")
    bundled = not native or native_transport == "urma"
    if bundled:
        import afd_deep_gemm as dg

        dg_root = Path(os.environ["AFD_DG_ROOT"]).resolve() / "afd_deep_gemm"
        check(Path(dg._C.__file__).resolve().parent == dg_root, "Wrong DG extension")
        if native:
            check(
                hasattr(dg._C.SymmBuffer, "urma_launches"),
                "Rebuild Native URMA with bash afd_va035_offline.sh build",
            )
    if not native:
        from afd_deep_gemm.mega import async_mega as spec

        from afd_plugin import __file__ as plugin
        from afd_plugin.v1.worker.npu.flash035 import FlashAttentionWorker

        check(Path(plugin).resolve().parent == ROOT / "afd_plugin", "Wrong AFD import")
        check(
            (
                spec.ATTENTION,
                spec.OWNERS,
                spec.SLOTS,
                spec.LAYERS,
                spec.HIDDEN,
                spec.TOPK,
                spec.LOCAL,
                spec.RECEIPT_WORDS,
            )
            == (4, 4, 2, 40, 5120, 6, 96, 5),
            "Unexpected DG geometry",
        )
        check(
            getattr(dg._C, "_async_return_on_idle", False),
            "Missing bounded FFN polling. Rerun bash afd_va035_offline.sh build",
        )
        check(
            getattr(dg._C, "_async_merge_capacity", None) == DG_MERGE_CAPACITY,
            "Missing runtime DG merge support. Rerun bash afd_va035_offline.sh build",
        )
        check(
            hasattr(dg._C._AsyncEndpoint, "interleaved"),
            "Missing DG source order support. Rerun bash afd_va035_offline.sh build",
        )
        check(
            hasattr(dg._C._AsyncEndpoint, "init_urma"),
            "Missing URMA support. Rerun bash afd_va035_offline.sh build",
        )
        check(
            getattr(dg._C, "_async_profile_words", None) == 32,
            "Rebuild the FFN extension with bash afd_va035_offline.sh build",
        )
        check(
            hasattr(dg._C._AsyncEndpoint, "urma_dispatch"),
            "Missing Dispatch transport support. Rerun bash afd_va035_offline.sh build",
        )
        check(
            hasattr(dg._C._AsyncEndpoint, "set_comm_rows"),
            "Missing FFN row controls. Rerun bash afd_va035_offline.sh build",
        )
        check(
            hasattr(dg._C._AsyncEndpoint, "set_combine_inflight_groups"),
            "Missing Combine window support. Rerun bash afd_va035_offline.sh build",
        )
        check(
            hasattr(dg._C._AsyncEndpoint, "set_dispatch_dedup"),
            "Missing Dispatch dedup. Rerun bash afd_va035_offline.sh build",
        )
        check(
            hasattr(dg._C._AsyncEndpoint, "set_send_bucket"),
            "Missing Send bucketing. Rerun bash afd_va035_offline.sh build",
        )
        check(
            hasattr(dg._C._AsyncEndpoint, "set_early_reduce"),
            "Missing early reduction. Rerun bash afd_va035_offline.sh build",
        )
        early_reduce = spec.selected_early_reduce()
        check(
            hasattr(dg._C._AsyncEndpoint, "set_combine_compress"),
            "Missing Combine compression. Rerun bash afd_va035_offline.sh build",
        )
        combine_compress = spec.selected_combine_compress()
        bucket = spec.selected_send_bucket()
        dedup = spec.selected_dedup()
        dispatch_rows, combine_rows = spec.comm_rows_per_step()
        check(
            hasattr(dg._C._AsyncEndpoint, "detail_profile_words"),
            "Rebuild for FFN traces with bash afd_va035_offline.sh build",
        )
        profiling = spec.profile_level()
        dispatch = os.environ.get("AFD_DG_DISPATCH_TRANSPORT", "mte")
        check(
            dispatch in spec.DISPATCH_TRANSPORTS,
            f"AFD_DG_DISPATCH_TRANSPORT must be one of {spec.DISPATCH_TRANSPORTS}",
        )
        transport = os.environ["AFD_DG_COMBINE_TRANSPORT"]
        check(
            transport in spec.COMBINE_TRANSPORTS,
            f"AFD_DG_COMBINE_TRANSPORT must be one of {spec.COMBINE_TRANSPORTS}",
        )
        check(
            getattr(dg._C, "_async_three_routes", False),
            "Rebuild for AIV routing with bash afd_va035_offline.sh build",
        )
        routes = spec.aiv_routes(dispatch, transport)
        spec.switched_eids(routes)
        dispatch = routes.dispatch
        combine_groups = spec.selected_combine_groups(transport)
        order = os.environ["AFD_DG_SOURCE_ORDER"]
        check(
            order in spec.SOURCE_ORDERS,
            f"AFD_DG_SOURCE_ORDER must be one of {spec.SOURCE_ORDERS}",
        )
        max_mbt = dg._C._async_max_mbt
        limit = int(os.environ["AFD_DG_MERGE_LIMIT"])
        check(1 <= limit <= DG_MERGE_CAPACITY, "AFD_DG_MERGE_LIMIT must be in 1..8")
        check(
            workload.mbt <= max_mbt <= 2 * spec.CAPACITY,
            f"AFD_MBT={workload.mbt} does not fit AFD_MAX_MBT={max_mbt}. "
            f"Run AFD_MAX_MBT={workload.mbt} bash afd_va035_offline.sh build",
        )
        print(
            "DG_RUNTIME",
            "max_mbt",
            max_mbt,
            "mbt",
            workload.mbt,
            "merge_limit",
            limit,
            "source_order",
            order,
            "dispatch_rows_per_step",
            dispatch_rows,
            "combine_rows_per_step",
            combine_rows,
            "combine_inflight_groups",
            combine_groups,
            "dispatch_mesh_aivs",
            routes.mesh,
            "combine_p1_aivs",
            routes.p1,
            "dispatch_p1_aivs",
            routes.dispatch_p1,
            "combine_mesh_aivs",
            routes.combine_mesh,
            "dispatch_dedup",
            dedup,
            "send_bucket",
            bucket,
            "early_reduce",
            early_reduce,
            "combine_compress",
            combine_compress,
            "dispatch_transport",
            dispatch,
            "combine_transport",
            transport,
            "ffn_profile",
            profiling,
        )
        check(
            callable(getattr(torch_npu, "npu_dynamic_mx_quant", None)),
            "Missing MX quantization",
        )
        print(
            "IMPORT",
            plugin,
            FlashAttentionWorker.__name__,
            dg._C.__file__,
            dg._C._async_dims,
        )
        kernels = dg.precompile_async(arch=3510, attn_ranks_per_dp=1)
        for op in ("async_attn_send", "async_attn_recv", "async_mega_ffn"):
            check(
                callable(getattr(dg, op)) and (kernels[op] / "kernel.o").is_file(),
                f"Missing {op}",
            )
    config = digest(MODEL / "config.json")
    check(
        config == "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
        "Wrong Flash config",
    )
    model = read(MODEL / "config.json")
    text = model.get("text_config", model)
    candidates = int(text["candidate_topk_blocks"]) * int(text["candidate_block_size"])
    check(
        int(text["index_topk"]) <= candidates <= MAX_MODEL_LEN,
        f"DeepSelect requires C1 candidate tokens {candidates} <= {MAX_MODEL_LEN}",
    )
    check(
        digest(MODEL / "tokenizer.json")
        == "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
        "Wrong Flash tokenizer",
    )
    index = MODEL / "model.safetensors.index.json"
    files = sorted(set(read(index)["weight_map"].values()))
    check(len(files) == 48, "Expected Flash 1017 48 shards")
    weights = {}
    for name in files:
        stat = (MODEL / name).stat()
        check(stat.st_size > 8, f"Invalid shard {name}")
        weights[name] = [stat.st_size, stat.st_mtime_ns]
    paths = [
        *HERE.glob("*.py"),
        ROOT / "afd_va035_offline.sh",
        *(ROOT / "afd_plugin").rglob("*.py"),
    ]
    if bundled:
        paths.append(Path(dg._C.__file__).resolve())
        paths.extend(dg_root.rglob("*.py"))
    if not native:
        paths.extend(path / "kernel.o" for path in kernels.values())
    signature = dict(
        manifest=manifest,
        model=str(MODEL.resolve()),
        config=config,
        max_model_len=MAX_MODEL_LEN,
        chunked_prefill=True,
        index=digest(index),
        tokenizer=digest(MODEL / "tokenizer.json"),
        template=digest(MODEL / "tokenizer_config.json"),
        weights=weights,
        source={str(p.relative_to(ROOT)): digest(p) for p in paths},
        rootinfo=digest(Path("/etc/hccl_rootinfo.json")),
        initial=INITIAL,
        margin=MARGIN,
        role="native" if native else "4A4F",
        force=not sys.argv[1].endswith("accuracy"),
        shape=asdict(workload),
        steps=STEPS,
        hw=[torch.npu.get_device_name(rank) for rank in range(TOTAL_CARDS)],
    )
    if native:
        signature["dg_build"] = dict(
            dispatch_transport="mte",
            combine_transport=native_transport,
            bundled=bundled,
        )
    else:
        # The fixed workspace and receipt sizes allow reusing the KV budget
        # across claim limits. Workload MBT remains part of the fingerprint.
        signature["dg_build"] = dict(
            max_mbt=max_mbt,
            rows_per_slot=spec.CAPACITY,
            merge_capacity=dg._C._async_merge_capacity,
            bytes_per_rank=spec.NBYTES,
            dispatch_rows_per_step=dispatch_rows,
            combine_rows_per_step=combine_rows,
            combine_inflight_groups=combine_groups,
            dispatch_mesh_aivs=routes.mesh,
            paired_mte=routes.paired_mte,
            mesh_aivs_per_domain=[(routes.mesh + 1) // 2, routes.mesh // 2]
            if routes.paired_mte
            else None,
            combine_p1_aivs=routes.p1,
            dispatch_p1_aivs=routes.dispatch_p1,
            combine_mesh_aivs=routes.combine_mesh,
            dispatch_dedup=dedup,
            send_bucket=bucket,
            early_reduce=early_reduce,
            combine_compress=combine_compress,
            send_bucket_min_tokens=dg._C._async_send_bucket_min_tokens,
            dispatch_transport=dispatch,
            combine_transport=transport,
            ffn_profile=profiling,
        )
    check(all("950" in name for name in signature["hw"]), "Expected A5")
    save(RUN / "preflight.json", signature)
    print("CHECK_OK", len(files), "shards", signature["hw"][0], MODEL)
    print("C1 candidate_tokens", candidates, "max_model_len", MAX_MODEL_LEN)


def check_heartbeats(started):
    # All workers share this host's monotonic clock. A completed worker
    # leaves a null timestamp so slow peers can still finish their reports.
    now = time.monotonic()
    for role in ("A", "F"):
        for rank in range(A_RANKS):
            path = RUN / f"heartbeat_{role}{rank}.json"
            if not path.exists():
                check(
                    now - started < WORKER_START_SECONDS, f"{role}{rank} did not start"
                )
                continue
            stamp = read(path)
            if stamp is not None:
                check(
                    now - stamp < HEARTBEAT_TIMEOUT_SECONDS,
                    f"{role}{rank} heartbeat lost",
                )


def supervise(mode, native):
    # Hold the three sockets simultaneously to obtain distinct ephemeral ports.
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(3)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        a, f, union = [s.getsockname()[1] for s in sockets]
    jobs = {}
    roles = (
        [("A", a, "0,1,2,3,4,5,6,7")]
        if native
        else [("F", f, "4,5,6,7"), ("A", a, "0,1,2,3")]
    )
    try:
        for role, port, mask in roles:
            command = [
                sys.executable,
                "-B",
                "-u",
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                "--nproc-per-node",
                str(len(mask.split(","))),
                "--master-addr",
                "127.0.0.1",
                "--master-port",
                str(port),
                "--max-restarts=0",
                str(HERE / "worker.py"),
                role,
                mode,
            ]
            env = dict(
                os.environ, ASCEND_RT_VISIBLE_DEVICES=mask, AFD_UNION_PORT=str(union)
            )
            if mode == "profile":
                folder = RUN / "profile" / role
                folder.mkdir(parents=True)
                command = [
                    "msprof",
                    f"--output={folder}",
                    "--task-time=l0",
                    "--aicore-shape=on",
                    "--ai-core=on",
                    "--ascendcl=on",
                    "--runtime-api=off",
                    "--task-memory=off",
                    "--msproftx=off",
                    "--storage-limit=20000MB",
                    *command,
                ]
            print("START", role, mask, port, union, RUN / f"{role}.log")
            with (RUN / f"{role}.log").open("wb") as log:
                jobs[role] = subprocess.Popen(
                    command,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        started = time.monotonic()
        deadline = started + TIMEOUT
        while True:
            status = {k: p.poll() for k, p in jobs.items()}
            errors = sorted(RUN.glob("error_*.txt"), key=lambda p: p.stat().st_mtime_ns)
            if errors:
                detail = errors[0].read_text()
                if len(detail) > 4800:
                    detail = detail[:3200] + "\n...\n" + detail[-1600:]
                print("FIRST_WORKER_ERROR", errors[0], detail)
                raise RuntimeError(f"Worker failed {status}")
            check(
                not any(status.values()),
                f"Role failure {status}, inspect {RUN}/[AF].log",
            )
            if not native:
                check_heartbeats(started)
            if all(value == 0 for value in status.values()):
                break
            check(time.monotonic() < deadline, "Job deadline exceeded")
            time.sleep(0.5)
    finally:
        active = (
            list(jobs.values()) if any(p.poll() != 0 for p in jobs.values()) else []
        )
        if active and not native:
            # Independent of the union TCPStore, whose owner may be the failed A.
            with suppress(OSError):
                (RUN / "abort").touch()
            deadline = time.monotonic() + ABORT_GRACE_SECONDS
            while any(p.poll() is None for p in active) and time.monotonic() < deadline:
                time.sleep(0.1)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for proc in active:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
            for proc in active:
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=40 if sig == signal.SIGTERM else 5)


def validate_accuracy(reports, results, native, identity):
    answers = [a for kind in ("answers", "choices") for r in reports for a in r[kind]]
    results["answers"] = answers
    mismatches = [
        (i, row["expected_id"], row["token"])
        for i, row in enumerate(answers)
        if row["token"] != row["expected_id"] or row["actual"] != row["expected"]
    ]
    if not native:
        slot_checks = [
            row for r in reports for rows in r["slots"].values() for row in rows
        ]
        diagnostics = {
            "long": [[a["token"] for a in r["answers"]] for r in reports],
            **{
                kind: [[a["token"] for a in r["slots"][kind]] for r in reports]
                for kind in ("swapped", "twins")
            },
        }
        print("SLOT_IDS", diagnostics)
        print("TWIN_DIFF", read(RUN / "twin_summary.json"))
        results["slot_checks"] = diagnostics
    check(
        len(answers) == 2 * TOTAL_CARDS and not mismatches,
        f"Answers={len(answers)} mismatches (index, expected, got)={mismatches}",
    )
    reference = RUN.parent / "native-accuracy.json"
    if native:
        if results["combine_transport"] == "urma":
            if reference.exists() and read(reference).get("compare_key") == identity:
                check(
                    read(reference)["answers"] == answers,
                    "Native MTE/URMA tokens differ",
                )
                results["native_match"] = True
            reference = RUN.parent / "native-urma-accuracy.json"
        save(reference, results)
    else:
        check(
            all(
                a["actual"] == a["expected"] and a["token"] == a["expected_id"]
                for a in slot_checks
            ),
            f"Incorrect swapped or repeated requests: {diagnostics}",
        )
        if reference.exists() and read(reference).get("compare_key") == identity:
            check(read(reference)["answers"] == answers, "Different native token IDs")
            results["native_match"] = True


def record_benchmark(results, native, reports):
    timed = os.environ.get("AFD_DG_LAYER_TIMING") == "1"
    if timed:
        results["layer_timing"] = layer_timing_stats(reports)
    shape = results["workload"]
    results["tokens_per_step"] = sum(
        n * b for n, b in zip(shape["lengths"], shape["batches"], strict=True)
    )
    suffix = f"-layers-{results['tokens_per_step']}" if timed else ""
    current = results["combine_transport"] if native else None
    references = {}
    for transport, name in (("mte", "native"), ("urma", "native-urma")):
        path = RUN.parent / f"{name}-benchmark{suffix}.json"
        if transport == current:
            save(path, results)
            continue
        if not path.exists():
            continue
        ref = read(path)
        if ref.get("compare_key") != results["compare_key"]:
            continue
        key = name.replace("-", "_")
        results[key + "_reference"] = ref["run"]
        results[key + "_workload"] = ref["workload"]
        results["ratio_to_" + key] = results["input_tps"] / ref["input_tps"]
        if timed and ref.get("tokens_per_step") == results["tokens_per_step"]:
            references[name] = ref
    if not timed:
        return
    # Only compare raw milliseconds at equal global work per step.
    records = []
    for label, data in [("current", results), *references.items()]:
        stats = data["layer_timing"]["pooled"]
        for segment in (
            "layers_0_19",
            "layers_20_39",
            "mixed",
            "transition",
            "outside",
        ):
            delta = (
                results["layer_timing"]["pooled"][segment]["mean_ms"]
                - stats[segment]["mean_ms"]
            )
            records.append(
                dict(
                    run=data["run"],
                    baseline=label,
                    dispatch_rows_per_step=data.get("dispatch_rows_per_step"),
                    combine_rows_per_step=data.get("combine_rows_per_step"),
                    combine_inflight_groups=data.get("combine_inflight_groups"),
                    dispatch_mesh_aivs=data.get("dispatch_mesh_aivs"),
                    combine_p1_aivs=data.get("combine_p1_aivs", 0),
                    dispatch_p1_aivs=data.get("dispatch_p1_aivs", 0),
                    combine_mesh_aivs=data.get("combine_mesh_aivs", 0),
                    dispatch_dedup=data.get("dispatch_dedup", False),
                    send_bucket=data.get("send_bucket", False),
                    early_reduce=data.get("early_reduce", False),
                    combine_compress=data.get("combine_compress", False),
                    dispatch_transport=data.get("dispatch_transport", "mte"),
                    transport=data["combine_transport"],
                    segment=segment,
                    samples=stats["samples"],
                    tokens_per_step=data["tokens_per_step"],
                    mean_front_rows=stats["mean_front_rows"],
                    mean_replay_rows=stats["mean_replay_rows"],
                    **stats[segment],
                    current_minus_reference_ms=delta,
                )
            )
        print("LAYER_TIMING", label, data["combine_transport"], json.dumps(stats))
    with (RUN / "layer_timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summary(mode, native, signature):
    width = TOTAL_CARDS if native else A_RANKS
    reports = [read(RUN / f"A{i}.json") for i in range(width)]
    attrs = read(RUN / "preflight.json")
    common = {
        k: v
        for k, v in attrs.items()
        if k not in {"source", "shape", "role", "dg_build"}
    }
    # Allow different budgets for a uniform input length. Skewed experiments
    # require an explicit comparison, never reuse an unrelated native result.
    shape = attrs["shape"]
    common["input_length"] = shape["lengths"][0]
    if len(set(shape["lengths"])) > 1 or len(set(shape["batches"])) > 1:
        common["dp_load"] = shape
    identity = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()
    results = dict(
        mode=mode,
        run=str(RUN),
        signature=signature,
        compare_key=identity,
        workload=shape,
    )
    if mode != "smoke":
        workspaces = ("workspace_s0",) if native else ("workspace_s0", "workspace_s1")
        results["first_generate_min_calls"] = {
            op: min(report["path"].get(op, 0) for report in reports)
            for op in ("prefill", "packed_qkv", "packed_c2", "mqa", "topk", *workspaces)
        }
    results["dg_build"] = attrs["dg_build"]
    results["dispatch_transport"] = attrs["dg_build"]["dispatch_transport"]
    results["combine_transport"] = attrs["dg_build"]["combine_transport"]
    if native and results["combine_transport"] == "urma":
        counts = [r["native_urma_launches"] for r in reports]
        results["first_generate_urma_launches"] = counts
    if not native:
        ffn = [read(RUN / f"F{i}.json") for i in range(A_RANKS)]
        check_dg_drain(reports, ffn)
        for key in (
            "dispatch_rows_per_step",
            "combine_rows_per_step",
            "combine_inflight_groups",
            "dispatch_mesh_aivs",
            "combine_p1_aivs",
            "dispatch_p1_aivs",
            "combine_mesh_aivs",
            "dispatch_dedup",
            "send_bucket",
            "early_reduce",
            "combine_compress",
        ):
            results[key] = results["dg_build"][key]
            check(all(f[key] == results[key] for f in ffn), f"FFN {key} mismatch")
        check(
            all(f["dispatch_transport"] == results["dispatch_transport"] for f in ffn),
            "FFN Dispatch transport mismatch",
        )
        check(
            all(f["combine_transport"] == results["combine_transport"] for f in ffn),
            "FFN Combine transport mismatch",
        )
        results["source_order"] = os.environ["AFD_DG_SOURCE_ORDER"]
        check(
            all(f["source_order"] == results["source_order"] for f in ffn),
            "FFN source order mismatch",
        )
        results["merge_limit"] = int(os.environ["AFD_DG_MERGE_LIMIT"])
        check(
            all(f["merge_limit"] == results["merge_limit"] for f in ffn),
            "FFN merge limit mismatch",
        )
        # Each F observes every original A ticket. Count it once, before merging.
        send_rows = [row[3] for row in ffn[0]["receipts"] if row[0]]
        bucket_min = results["dg_build"]["send_bucket_min_tokens"]
        results["merge_all_phases"] = [dg_merge_stats(f) for f in ffn]
        results["F_free_GiB"] = [round(r["memory"]["free"] / GIB, 2) for r in ffn]
        results["F_idle_polls"] = [f["idle_polls"] for f in ffn]
        results["F_close_polls"] = [f["close_polls"] for f in ffn]
        intervals = {}
        results["F_routes_all_phases"] = [sum(f["per_task"]) for f in ffn]
        if mode != "smoke":
            results["stages"] = reports[0]["stages"]
            results["A_free_GiB"] = [
                round(r["memory"]["free"] / GIB, 2) for r in reports
            ]
            for phase in ("steady", "probe", "profile"):
                if phase in reports[0]:
                    results[phase + "_routes_per_F"] = check_forced_load(
                        reports, ffn, phase
                    )
                    start = sum(r[phase]["first_task"] for r in reports)
                    stop = sum(r[phase]["end_task"] for r in reports)
                    intervals[phase] = (start, stop)
                    results[phase + "_send_bucket"] = {
                        "tickets": stop - start,
                        "bucketed": sum(n >= bucket_min for n in send_rows[start:stop])
                        if results["send_bucket"]
                        else 0,
                    }
                    results[phase + "_merge"] = [
                        dg_merge_stats(f, start, stop) for f in ffn
                    ]
            if mode in ("benchmark", "profile"):
                check(
                    all(
                        r["memory"]["resident_peak"] + MARGIN <= r["memory"]["total"]
                        for r in reports
                    ),
                    "Insufficient A memory margin on cold restart",
                )
        if results["dg_build"]["ffn_profile"]:
            pipeline = PipelineReport()
            for f in ffn:
                records = read(RUN / f"pipeline-F{f['rank']}.json")
                add_worker(
                    pipeline,
                    f,
                    records,
                    intervals or {"all": (0, sum(f["claim_sizes"]))},
                    ffn_profile=results["dg_build"]["ffn_profile"],
                    mbt=shape["mbt"],
                    merge_limit=results["merge_limit"],
                    source_order=results["source_order"],
                    dispatch_rows_per_step=results["dispatch_rows_per_step"],
                    combine_rows_per_step=results["combine_rows_per_step"],
                    combine_inflight_groups=results["combine_inflight_groups"],
                    dispatch_mesh_aivs=results["dispatch_mesh_aivs"],
                    combine_p1_aivs=results["combine_p1_aivs"],
                    dispatch_p1_aivs=results["dispatch_p1_aivs"],
                    combine_mesh_aivs=results["combine_mesh_aivs"],
                    dispatch_dedup=results["dispatch_dedup"],
                    send_bucket=results["send_bucket"],
                    early_reduce=results["early_reduce"],
                    combine_compress=results["combine_compress"],
                    dispatch_transport=results["dispatch_transport"],
                    combine_transport=results["combine_transport"],
                )
            results["ffn_pipeline"] = "ffn_pipeline.csv"
            pipeline.save(RUN / results["ffn_pipeline"])
            if pipeline.level == 2:
                results["ffn_groups"] = "ffn_groups.csv.gz"
                results["ffn_group_summary"] = "ffn_group_summary.csv"
    if mode.endswith("accuracy"):
        validate_accuracy(reports, results, native, identity)
    if mode == "full":
        smoke = [r["smoke"] for r in reports]
        count = 4
        check(
            all(r["repeat"] and r["sent"] == r["received"] == count for r in smoke),
            "Incomplete startup smoke",
        )
        results["smoke"] = smoke
        accuracy = [r["accuracy"] for r in reports]
        # Compare the fixed 4K accuracy phase to native, regardless of
        # the calibration workload and the engine's forced routing setting.
        base = dict(common, force=False, input_length=PROMPT)
        base.pop("dp_load", None)
        key = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
        results["accuracy"] = dict(
            compare_key=key, routing="real", stages=accuracy[0]["stages"]
        )
        validate_accuracy(accuracy, results["accuracy"], False, key)
        save(RUN / "accuracy.json", results["accuracy"])
    if mode in ("calibrate", "full"):
        results["kv_bytes"] = physical_budget(
            [r["memory"] for r in reports], INITIAL, MARGIN
        )
        save(RUN / "calibration.json", results)
        save(BUDGET, results)
    if mode.endswith("benchmark"):
        results.update(throughput(reports, width))
        record_benchmark(results, native, reports)
    if mode == "profile":
        found = sorted((RUN / "profile").rglob("op_summary*.csv"))
        check(
            all(
                len(list((RUN / "profile" / role).rglob("op_summary*.csv"))) >= A_RANKS
                for role in ("A", "F")
            ),
            "Missing msprof exports",
        )
        with (RUN / "profile_index.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["role", "op_summary"])
            writer.writerows(
                (p.relative_to(RUN / "profile").parts[0], str(p)) for p in found
            )
        results["profile"] = "3 measured forwards, exclude startup/warmup and drain"
    if not native and os.environ.get("AFD_DG_PORT_CHECK") == "1":
        results["port_flits"] = "port_flits.csv"
        results["port_flits_by_port"] = "port_flits_by_port.csv"
        results["port_issues"] = summarize_flits(
            RUN, [(RUN, "serve", rank) for rank in range(A_RANKS, TOTAL_CARDS)]
        )
    save(RUN / "summary.json", results)
    check(
        not results.get("port_issues"), "Incomplete port validation. See port_flits.csv"
    )
    print("PASS", json.dumps(results, ensure_ascii=False))


def stop(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    mode = sys.argv[1]
    native = mode.startswith("native-")
    check(
        STEPS > MIN_STEPS and min(INITIAL, MARGIN) > 0, "Invalid calibration parameters"
    )
    # Release any runtime resources created by imports before torchrun.
    if len(sys.argv) > 2 and sys.argv[2] == "preflight":
        preflight(native)
        raise SystemExit(0)
    subprocess.run([sys.executable, "-B", __file__, mode, "preflight"], check=True)
    signature = read(RUN / "preflight.json")
    fingerprint = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()
    if mode != "check":
        kv = INITIAL
        if mode in ("benchmark", "profile"):
            check(BUDGET.is_file(), "Run calibrate first")
            budget = read(BUDGET)
            check(
                budget["signature"] == fingerprint, "Stale calibration, rerun calibrate"
            )
            kv = budget["kv_bytes"]
        os.environ["AFD_KV_BYTES"] = str(kv)
        supervise(mode, native)
        summary(mode, native, fingerprint)
