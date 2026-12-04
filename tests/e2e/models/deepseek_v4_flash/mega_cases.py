# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A5 async Mega device matrix, separate from the four-operator CAM cases."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple
from urllib.parse import urlparse

from tests.e2e.cancellation import cancellable_run
from tests.e2e.case import (
    Case,
    CaseEnvironment,
    DboConfig,
    Deployment,
    Gsm8kSettings,
    Gsm8kTask,
    JsonValue,
    Mrv2Check,
    Phase,
    Role,
)
from tests.e2e.models.deepseek_v4_flash.completions import CompletionTask


class MegaShape(NamedTuple):
    attention: int
    ffn: int
    tp: int
    dbo: bool
    flashcomm1: bool


MEGA_CASES = MappingProxyType(
    {
        "mega-2a2f-tp1": MegaShape(2, 2, 1, False, False),
        "mega-2a2f-tp1-dbo": MegaShape(2, 2, 1, True, False),
        "mega-4a4f-tp1": MegaShape(4, 4, 1, False, False),
        "mega-4a4f-tp1-dbo": MegaShape(4, 4, 1, True, False),
        "mega-4a4f-tp2": MegaShape(4, 4, 2, False, False),
        "mega-4a4f-tp2-dbo": MegaShape(4, 4, 2, True, False),
        "mega-4a4f-tp2-fc1": MegaShape(4, 4, 2, False, True),
        "mega-4a4f-tp2-dbo-fc1": MegaShape(4, 4, 2, True, True),
    }
)


@dataclass(frozen=True)
class MegaPrefillTask:
    """The recipe's first-token timing protocol using the installed vLLM CLI."""

    def resolve(
        self, environment: Mapping[str, str]
    ) -> tuple[MegaPrefillTask, tuple[str, ...]]:
        return self, ()

    def execute(
        self, *, base_url: str, model_name: str, checkpoint: str, output_path: Path
    ) -> dict[str, JsonValue]:
        if not os.environ.get("AFD_MEGA_RESERVED_RUN"):
            raise RuntimeError("run qualification through tests.npu.mega_device_guard")
        parsed = urlparse(base_url)
        count = int(os.environ.get("AFD_MEGA_BENCH_REQUESTS", "64"))
        rate = float(os.environ.get("AFD_MEGA_BENCH_RPS", "3"))
        if count < 1 or not math.isfinite(rate) or rate <= 0:
            raise ValueError("benchmark count and rate must be positive")
        output_path.mkdir(parents=True, exist_ok=True)
        command = [
            os.environ.get("AFD_NPU_E2E_VLLM_BIN", "vllm"),
            "bench",
            "serve",
            "--backend",
            "vllm",
            "--model",
            model_name,
            "--tokenizer",
            checkpoint,
            "--tokenizer-mode",
            "deepseek_v4",
            "--trust-remote-code",
            "--host",
            parsed.hostname or "127.0.0.1",
            "--port",
            str(parsed.port or 80),
            "--endpoint",
            "/v1/completions",
            "--num-prompts",
            str(count),
            "--request-rate",
            str(rate),
            "--num-warmups",
            "2",
            "--seed",
            "603",
            "--temperature",
            "0",
            "--extra-body",
            '{"add_special_tokens":false}',
            "--percentile-metrics",
            "ttft,e2el",
            "--metric-percentiles",
            "50,90,99",
            "--save-result",
            "--save-detailed",
            "--result-dir",
            str(output_path),
            "--result-filename",
            "benchmark.json",
        ]
        workload: dict[str, JsonValue]
        dataset = os.environ.get("AFD_MEGA_BENCH_DATASET")
        if dataset:
            path = Path(dataset).resolve()
            command.extend(
                [
                    "--dataset-name",
                    "custom",
                    "--dataset-path",
                    str(path),
                    "--skip-chat-template",
                    "--custom-output-len",
                    "1",
                    "--disable-shuffle",
                ]
            )
            workload = {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        else:
            command.extend(
                [
                    "--dataset-name",
                    "random",
                    "--random-input-len",
                    "4096",
                    "--random-output-len",
                    "1",
                ]
            )
            workload = {
                "kind": "random",
                "seed": 603,
                "input_len": 4096,
                "output_len": 1,
            }
        (output_path / "command.json").write_text(
            json.dumps({"command": command, "workload": workload}, indent=2)
        )
        with (output_path / "client.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)

            def cleanup() -> None:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)

            with cancellable_run(cleanup):
                code = process.wait(timeout=7200)
            if code:
                raise RuntimeError(f"vLLM bench failed ({code}); see client.log")
        result = json.loads((output_path / "benchmark.json").read_text())
        if result.get("completed") != count or result.get("failed", 0):
            raise RuntimeError("prefill benchmark did not complete every request")
        return {"completed": count, "benchmark": str(output_path / "benchmark.json")}


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend != "npu":
        raise ValueError("async Mega qualification requires the NPU backend")
    shape = MEGA_CASES[case_id]
    attention_config = (
        ("enable_fused_mc2", False),
        ("enable_flashcomm1", shape.flashcomm1),
        ("multistream_dsv4_dsa_overlap", False),
    )
    # Evidence is collected on Attention only: the fused FFN executor has a
    # single device-selected lane, not the model runner's two-ubatch path.
    evidence = (Mrv2Check(("attention",), dbo=True),) if shape.dbo else ()
    return Case(
        id=case_id,
        model="DeepSeek-V4-Flash",
        served_model_name_prefix="mega-flash",
        deployment=Deployment(
            backend="npu",
            connector="CAMAsyncMegaAFDConnector",
            compute_gate_on_attention=True,
            attention=Role(
                shape.attention // shape.tp,
                shape.tp,
                dbo=DboConfig(2, 8) if shape.dbo else None,
                vllm_args=(
                    "--no-disable-hybrid-kv-cache-manager",
                    "--tool-call-parser",
                    "deepseek_v4",
                    "--enable-auto-tool-choice",
                    "--reasoning-parser",
                    "deepseek_v4",
                ),
                additional_config=attention_config,
            ),
            ffn=Role(
                shape.ffn,
                additional_config=(
                    ("enable_fused_mc2", False),
                    ("enable_flashcomm1", False),
                    ("multistream_dsv4_dsa_overlap", False),
                ),
            ),
            max_num_seqs=32,
            max_num_batched_tokens=4096,
            shutdown_timeout_s=90,
            worker_shutdown_timeout_s=60,
            termination_timeout_s=120,
        ),
        common_vllm_args=(
            "--seed",
            "1024",
            "--api-server-count",
            "1",
            "--dtype",
            "bfloat16",
            "--trust-remote-code",
            "--tokenizer-mode",
            "deepseek_v4",
            "--max-model-len",
            "8192",
            "--block-size",
            "128",
            "--gpu-memory-utilization",
            "0.9",
            "--no-enable-prefix-caching",
            "--enable-chunked-prefill",
        ),
        phases=(
            Phase(
                "low-load-decode", CompletionTask(num_requests=1, answer_repetitions=8)
            ),
            Phase(
                "concurrent-decode",
                CompletionTask(
                    num_requests=32, answer_repetitions=8, first_request_index=1
                ),
                evidence,
            ),
            Phase(
                "repeat-decode",
                CompletionTask(
                    num_requests=32, answer_repetitions=8, first_request_index=33
                ),
                evidence,
            ),
            Phase(
                "gsm8k",
                Gsm8kTask(
                    Gsm8kSettings(
                        sample_limit=300,
                        minimum_samples=300,
                        threshold=0.85,
                        num_concurrent=16,
                    )
                ),
            ),
            Phase("prefill-performance", MegaPrefillTask(), evidence),
        ),
    )


if __name__ == "__main__":
    from tests.e2e.runner import case_main

    raise SystemExit(case_main(build_case, tuple(MEGA_CASES)))
