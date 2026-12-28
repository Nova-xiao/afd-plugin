# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Build the communication-only test without replacing the installed DG package."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DG = HERE.parents[2] / "csrc/npu/deep_gemm"


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"Review DG test instrumentation at {old!r}")
    return text.replace(old, new)


def prepare_paths(target: Path) -> None:
    """Inject explicitly selected links in the private host build only."""
    host = target / "csrc"
    shutil.copy2(HERE / "matched_routes.hpp", host)
    backend = host / "backends/urma.hpp"
    # Direct links use pair-local ranks. Resolve their real rank graph links
    # before creating the pair, then reuse DG's queue and memory setup.
    code = replace_once(
        backend.read_text(),
        "const ExchangePorts& exchange_ports):",
        "const ExchangePorts& exchange_ports, "
        "const std::vector<CommLink>& selected = {}):",
    )
    backend.write_text(
        replace_once(
            code,
            "CommLink* links = nullptr;",
            """if (!selected.empty()) {
                peers.push_back(selected.at(peer_idx));
                continue;
            }
            CommLink* links = nullptr;""",
        )
    )


def prepare_hybrid(target: Path) -> None:
    """Instantiate both DG transport specializations inside the test JIT."""
    include = target / "afd_deep_gemm/include/deep_gemm"
    code = (include / "async_mega_ffn.hpp").read_text()
    # The two advance_* closures are local to the FFN function. Reuse their
    # definitions and initialization verbatim, replacing only the test driver.
    start = (
        "template <uint32_t Group, bool kLowLatency, CommPath path = CommPath::Full>"
    )
    end = "    if constexpr (path != CommPath::Full) {"
    if code.count(start) != 1 or code.count(end) != 1:
        raise RuntimeError("DG communication loop changed. Review the hybrid driver")
    stages = code[code.index(start) : code.index(end)]
    if not all(
        f"auto advance_{op} =" in stages for op in ("dispatch_pull", "combine_push")
    ):
        raise RuntimeError("Missing DG communication stages")

    # Keep the reader on the original channel table. A write needs its own
    # table for BOTH the local SQ/CQ and the remote EID and memory token.
    stages = replace_once(
        stages, "__gm__ void* channels,", "__gm__ void* channels, __gm__ void* writes,"
    )
    stages = replace_once(
        stages, "(wqe_addr), channels, rank_idx,", "(wqe_addr), writes, rank_idx,"
    )
    (include / "dg_comm_steps.inc").write_text(stages)

    # Only the private build of the benchmark can override CTP selection.
    # Reuse DG's registration, peer pairing, connection and teardown verbatim.
    backend = target / "csrc/backends/urma.hpp"
    code = replace_once(
        backend.read_text(),
        "const ExchangePorts& exchange_ports):",
        "const ExchangePorts& exchange_ports, "
        "const std::function<CommLink(uint32_t, const CommLink*, uint32_t)>& "
        "pick = {}):",
    )
    backend.write_text(
        replace_once(
            code,
            "peers.push_back(links[link_idx]);",
            "peers.push_back(pick ? pick(peer_idx, links, num_links) "
            ": links[link_idx]);",
        )
    )
    shutil.copy2(HERE / "hybrid_loop.hpp", include)
    shutil.copy2(HERE / "hybrid_routes.hpp", target / "csrc")


def build(
    root: Path,
    engines: list[str],
    directions: list[str],
    *,
    topology: bool = False,
    matched_paths: bool = False,
) -> Path:
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("Source the CANN set_env.sh before building DG")
    target = root / "dg"
    target.mkdir()
    for name in ("setup.py", "LICENSE", "afd_deep_gemm/__init__.py"):
        (target / name).parent.mkdir(exist_ok=True)
        shutil.copy2(DG / name, target / name)
    for name in ("csrc", "third-party", "afd_deep_gemm/include", "afd_deep_gemm/mega"):
        shutil.copytree(
            DG / name, target / name, ignore=shutil.ignore_patterns("__pycache__")
        )
    source = "topology.cpp" if topology else "bindings.cpp"
    shutil.copy2(HERE / source, target / "csrc/python_api.cpp")
    if matched_paths:
        prepare_paths(target)
    elif "hybrid" in engines:
        prepare_hybrid(target)
    if topology:
        # The host probe exports only graph and bind, without DG device kernels.
        (target / "afd_deep_gemm/__init__.py").write_text("")
    header = target / "afd_deep_gemm/include/deep_gemm/layout/async_capacity.hpp"
    header.write_text(
        header.read_text().replace("kCapacity = 4096;", "kCapacity = 16384;")
    )
    env = dict(os.environ, DG_JIT_CACHE_DIR=str(target / "cache"))
    with (root / "build.log").open("w") as log:

        def run(cmd: list[str]) -> None:
            print(" ".join(cmd), file=log, flush=True)
            subprocess.run(
                cmd,
                cwd=target,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

        run([sys.executable, "setup.py", "build_ext", "--inplace"])
        variants = [
            (d, e == "urma" or e == "hybrid", e == "hybrid")
            for e in engines
            if e != "ccu"
            for d in directions
        ]
        if variants:
            run(
                [
                    sys.executable,
                    "-c",
                    (
                        "from pathlib import Path\nimport afd_deep_gemm as dg\n"
                        "root = Path('afd_deep_gemm').resolve()\n"
                        "assert Path(dg._C.__file__).resolve().parent == root\n"
                        f"for args in {variants!r}:\n"
                        "    dg._C._comm_compile(dg.__version__, str(root), *args)"
                    ),
                ]
            )
        if "ccu" in engines:
            includes = [
                "include/hcomm/ccu",
                "pkg_inc/hcomm/ccu",
                "include",
                "include/hccl",
                "include/hcomm",
                "pkg_inc",
                "pkg_inc/hccl",
                "pkg_inc/hcomm",
            ]
            try:
                run(
                    [
                        os.environ.get("CXX", "g++"),
                        "-std=c++17",
                        "-O2",
                        "-shared",
                        "-fPIC",
                        *(f"-I{home}/{inc}" for inc in includes),
                        str(HERE / "ccu.cpp"),
                        f"-L{home}/lib64",
                        "-lascendcl",
                        "-lruntime",
                        "-lhccl",
                        "-lhccl_fwk",
                        "-lhcomm",
                        "-o",
                        "ccu.so",
                    ]
                )
            except subprocess.CalledProcessError:
                # Preserve independent AIV results and report CCU as incomplete.
                print(f"CCU compilation failed. See {root / 'build.log'}")
    return target
