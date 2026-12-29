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


def prepare_paths(target: Path) -> None:
    """Inject explicitly selected links in the private host build only."""
    host = target / "csrc"
    shutil.copy2(HERE / "matched_routes.hpp", host)


def build(
    root: Path,
    engines: list[str],
    directions: list[str],
    *,
    topology: bool = False,
    matched_paths: bool = False,
    dispatch_transport: str = "urma",
    combine_transport: str = "urma",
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
            (
                d,
                dispatch_transport == "urma" if e == "hybrid" else e == "urma",
                e == "hybrid",
                combine_transport == "urma" if e == "hybrid" else e == "urma",
            )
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
