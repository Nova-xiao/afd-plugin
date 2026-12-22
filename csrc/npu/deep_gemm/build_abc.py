"""Generate private copies of DG fd5d22d for synchronous reduction experiments."""

import argparse
import difflib
import hashlib
import json
import os
import shutil
from pathlib import Path

VARIANTS = "ABC"
ROOT = Path(__file__).resolve().parent
INCLUDE = Path("afd_deep_gemm/include/deep_gemm")


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one source anchor {old!r}")
    return text.replace(old, new)


def until(text, start, end, new):
    a = text.index(start)
    b = text.index(end, a)
    return replace(text, text[a:b], new)


def defer(source):
    # The drain itself can reduce individual tokens before all peers complete.
    # Move its final peer wait in front of the drain on every reading AIV.
    x = until(
        source,
        "            if constexpr (not kLowLatency)\n                advance_combine_reduce",  # noqa: E501
        "        }\n    }\n}",
        "",
    )
    x = until(
        x,
        "        // Return epilogue credits and submit sends",
        "        if constexpr (kLowLatency) {",
        "",
    )
    a = x.index("    // Empty ranks also wait for peer writes")
    b = x.index("\n}", a)
    wait = replace(
        x[a:b],
        "peer_idx = aiv_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAIVs",
        "peer_idx = 0; peer_idx < kConfig.num_ranks; ++peer_idx",
    )
    wait = replace(
        wait,
        "// Empty ranks also wait for peer writes before the next invocation reuses scratch",  # noqa: E501
        "// Every reader waits for all peer payloads, including empty ranks.",
    )
    x = x[:a] + x[b:]
    anchor = "    constexpr uint32_t kEnd = UBSizeBytes - (kLowLatency"
    return replace(
        x, anchor, wait + "\n    asc_sync_data_barrier(DSB_DDR);\n\n" + anchor
    )


def final_only(source, comm):
    # Preserve count exchange, the source -> output mapping and the local
    # kCombineSent counter at each ring reuse point. Remove the reverse pass.
    comm = until(
        comm,
        "    // Large-batch early reduction needs each route",
        "\n}\n\n#undef DG_SIMT_WAIT_UNTIL",
        "",
    )
    comm = replace(
        comm, "(expert_idx / kNumExpertsPerRank << 24) | 0x00ffffffu;", "0u;"
    )
    x = replace(
        source, "<deep_gemm/comm/mega_moe.hpp>", "<deep_gemm/comm/mega_moe_C.hpp>"
    )
    x = replace(
        x,
        "const uint32_t pool_block_end = min(static_cast<uint32_t>(published_prefix) + kNumCompletionMBlocks, num_routed_m_blocks);",  # noqa: E501
        "const uint32_t pool_block_end = num_routed_m_blocks;",
    )
    x = replace(
        x,
        "published_prefix = pool_block_end == num_routed_m_blocks ? ~uint64_t{0} : pool_block_end;",  # noqa: E501
        "published_prefix = ~uint64_t{0};",
    )
    x = until(
        x,
        "                } else if (not is_route_ready(dst_metadata)) {",
        "                }\n            }\n        }",
        "",
    )
    return x, comm


def generate(target):
    target = target.resolve()
    if target.parent != ROOT / "build" or any(target.iterdir()):
        raise ValueError("Expected new empty experiment directory")
    for name in ("csrc", "third-party", "afd_deep_gemm"):
        shutil.copytree(
            ROOT / name,
            target / name,
            ignore=shutil.ignore_patterns("*.so", "__pycache__"),
        )
    for name in ("setup.py", "env.sh"):
        shutil.copy2(ROOT / name, target / name)
    headers = target / INCLUDE
    original = (headers / "mega_moe.hpp").read_text()
    comm = (headers / "comm/mega_moe.hpp").read_text()
    b = defer(original)
    c, alt = final_only(b, comm)
    for path, s in [
        ("mega_moe_B.hpp", b),
        ("mega_moe_C.hpp", c),
        ("comm/mega_moe_C.hpp", alt),
    ]:
        (headers / path).write_text(s)

    def diff(one, two, name):
        return "".join(
            difflib.unified_diff(
                one.splitlines(True), two.splitlines(True), "a/" + name, "b/" + name
            )
        )

    (target / "A-B.diff").write_text(diff(original, b, "mega_moe.hpp"))
    (target / "B-C.diff").write_text(
        diff(b, c, "mega_moe.hpp") + diff(comm, alt, "comm/mega_moe.hpp")
    )
    # Only the experimental extension has the selector. Changing the included
    # file changes the DeepJIT cache key without changing the launch ABI.
    path = target / "csrc/jit_kernels/mega_moe.hpp"
    s = replace(
        path.read_text(),
        "struct MegaMoEArgs {",
        """static thread_local int abc_variant = 0;
struct MegaMoEArgs {""",
    )
    s = replace(
        s, "#include <deep_gemm/mega_moe.hpp>", "#include <deep_gemm/mega_moe{}.hpp>"
    )
    s = replace(
        s,
        "        config.num_ranks, config.num_experts,",
        """        abc_variant == 0 ? "" : (abc_variant == 1 ? "_B" : "_C"),
        config.num_ranks, config.num_experts,""",
    )
    s = replace(
        s,
        '    return fmt::format(R"(',
        """    DJ_HOST_ASSERT(!is_low_latency && !fp32 && !fused_rms);
    return fmt::format(R"(""",
    )
    path.write_text(s)
    path = target / "csrc/python_api.cpp"
    path.write_text(
        replace(
            path.read_text(),
            '    m.def("_precompile",',
            """    m.def("_abc", [](int mode) {
        DJ_HOST_ASSERT(mode >= 0 && mode < 3);
        deep_gemm::abc_variant = mode;
    });
    m.def("_precompile",""",
        )
    )


def compile_all(target):
    import sys

    import torch

    sys.path.insert(0, str(target))
    import afd_deep_gemm as dg

    if Path(dg._C.__file__).resolve().parent != target / "afd_deep_gemm":
        raise RuntimeError("Unexpected extension")
    manifest = {}
    for world in (4, 8):
        hashes = set()
        for i, v in enumerate(VARIANTS):
            dg._C._abc(i)
            args = (world, 384, 65536, 6, 5120, 2304, 1)
            entry = dg.precompile(*args, arch=3510)
            obj = entry / "kernel.o"
            data = obj.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            stamp = obj.stat().st_mtime_ns
            if not (
                entry.is_relative_to(os.environ["DG_JIT_CACHE_DIR"])
                and data.startswith(b"\x7fELF")
                and digest not in hashes
                and dg.precompile(*args, arch=3510) == entry
                and obj.stat().st_mtime_ns == stamp
            ):
                raise RuntimeError(f"Build or JIT reuse failed {world} {v}")
            hashes.add(digest)
            manifest[f"{world}{v}"] = dict(
                kernel=entry.name, sha256=digest, bytes=len(data)
            )
            print("ABC_ELF", world, v, len(data), digest, entry, flush=True)
    if torch.npu.is_initialized():
        raise RuntimeError("Offline compilation created NPU context")
    (target / "abc.json").write_text(json.dumps(manifest, indent=2))
    print("ABC_BUILD_OK", target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "compile"))
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    (generate if args.mode == "generate" else compile_all)(args.target.resolve())
