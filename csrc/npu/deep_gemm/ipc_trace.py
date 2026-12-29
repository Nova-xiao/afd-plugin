# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Trace a split DG window's HCCL and ACL IPC calls in benchmark workers only."""

from __future__ import annotations

import csv
import ctypes as ct
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve()
LIBRARY = "dg_ipc_trace.so"
RANKS = 8
COMPONENTS = ("hccl", "hcomm", "runtime", "driver")
LOADED = re.compile(
    r"lib(?:hccl(?:_fwk)?|hcomm|ascendcl|runtime|ascend_hal|acl_rt)\.so(?:\..*)?$"
)


def build(root: Path) -> None:
    """Compile against the headers used by the DG host extension."""
    include = Path(os.environ["ASCEND_HOME_PATH"]) / "include"
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-pthread",
            f"-I{include}",
            f"-I{include}/hccl",
            f"-I{include}/hcomm",
            str(HERE.with_suffix(".cpp")),
            "-ldl",
            "-o",
            str(root / LIBRARY),
        ],
        check=True,
    )


def worker(root: Path, label: str, command: list[str]) -> None:
    # torchrun starts this entry point once per worker. Re-exec before torch
    # loads any ACL library, without injecting the interposer into torchrun.
    directory = root / label / "ipc"
    directory.mkdir(parents=True, exist_ok=True)
    lib = str((root / LIBRARY).resolve())
    if not Path(lib).is_file() or re.search(r"[\s:]", lib):
        raise ValueError(f"Invalid IPC tracer path {lib}")
    env = dict(os.environ, AFD_DG_IPC_DIR=str(directory.resolve()))
    env["AFD_DG_IPC_ORIGINAL_PRELOAD"] = env.get("LD_PRELOAD", "")
    env["LD_PRELOAD"] = os.pathsep.join(filter(None, (lib, env.get("LD_PRELOAD"))))
    os.execve(sys.executable, [sys.executable, *command], env)


def package_versions(libraries: list[Path]) -> dict:
    """Use the loaded ACL dependency tree only, without loading a second CANN."""
    for path in libraries:
        try:
            api = ct.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
            query = api.aclsysGetVersionNum
        except (AttributeError, OSError):
            continue
        query.argtypes = [ct.c_char_p, ct.POINTER(ct.c_int32)]
        query.restype = ct.c_int
        result = {}
        for name in COMPONENTS:
            value = ct.c_int32()
            rc = query(ct.create_string_buffer(name.encode()), ct.byref(value))
            result[name] = {"rc": rc, "version": value.value if rc == 0 else None}
        return result
    return {}


def version_file(path: Path) -> str:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    match = re.search(r"(?im)^\s*(?:version|driver_version)\s*=\s*(\S+)", text)
    return match[1] if match else ""


def loaded_versions() -> dict:
    libraries = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[-1].startswith("/"):
            continue
        path = Path(fields[-1].removesuffix(" (deleted)"))
        if path in libraries or not LOADED.fullmatch(path.name):
            continue
        meta = {"inode": fields[4]}
        libraries[path] = meta
        try:
            with path.open("rb") as stream:
                if str(os.fstat(stream.fileno()).st_ino) != fields[4]:
                    meta["error"] = "different inode on disk"
                    continue
                meta["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            meta["error"] = str(exc)
    packages = package_versions(list(libraries))
    # These are package labels. Keep them separate from loaded ELF identities.
    info = {}
    roots = {p.parent.parent for p in libraries}
    if home := os.environ.get("ASCEND_HOME_PATH"):
        roots.add(Path(home).resolve())
    for parent in sorted(roots):
        for name in COMPONENTS:
            file = parent / "share" / "info" / name / "version.info"
            if value := version_file(file):
                info[str(file)] = value
    driver = Path("/usr/local/Ascend/driver/version.info")
    if value := version_file(driver):
        info[str(driver)] = value
    return dict(
        pid=os.getpid(),
        rank=int(os.environ["LOCAL_RANK"]),
        packages=packages,
        files=info,
        libraries={str(k): v for k, v in libraries.items()},
        environment={
            name: os.getenv(name)
            for name in (
                "ASCEND_HOME_PATH",
                "HCCL_OP_EXPANSION_MODE",
                "HCCL_NPU_SOCKET_PORT_RANGE",
                "ASCEND_RT_VISIBLE_DEVICES",
            )
        },
    )


@contextmanager
def window(**settings) -> Iterator[None]:
    folder = os.environ.pop("AFD_DG_IPC_DIR", None)
    if not folder:
        yield
        return
    # Child tools such as hccn_tool should not inherit the worker tracer.
    if original := os.environ.pop("AFD_DG_IPC_ORIGINAL_PRELOAD", ""):
        os.environ["LD_PRELOAD"] = original
    else:
        os.environ.pop("LD_PRELOAD", None)
    rank = int(os.environ["LOCAL_RANK"])
    prefix = Path(folder) / f"rank{rank}"
    symbols = ct.CDLL(None)
    begin = symbols.afd_dg_ipc_begin
    begin.argtypes = [ct.c_char_p]
    begin.restype = ct.c_int
    end = symbols.afd_dg_ipc_end
    end.argtypes = []
    end.restype = None
    if begin(os.fsencode(prefix.with_suffix(".tsv"))) != 0:
        raise RuntimeError(f"Cannot start IPC trace for rank {rank}")
    try:
        yield
    finally:
        end()
        metadata = loaded_versions()
        metadata["access_link_type"] = symbols.afd_dg_ipc_access_link()
        metadata["settings"] = settings
        prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2))


def driver_info() -> dict:
    result = {}
    try:
        proc = subprocess.run(
            ["npu-smi", "info"],
            text=True,
            errors="replace",
            capture_output=True,
            timeout=15,
            check=False,
        )
        result["rc"] = proc.returncode
        # Only retain the version banner, never the machine's process table.
        result["banner"] = next(
            (s.strip() for s in proc.stdout.splitlines() if "npu-smi" in s.lower()), ""
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["error"] = str(exc)
    return result


def prepare(folder: Path) -> None:
    directory = folder / "ipc"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "driver.json").write_text(json.dumps(driver_info(), indent=2))


def mappings(events: list[dict], link_type: int) -> list[dict]:
    """Join by channel and exact VA. Match access attributes by key in call order."""
    channels = {}
    imports = defaultdict(list)
    attrs = defaultdict(list)
    for event in sorted(events, key=lambda x: int(x["start_ns"])):
        api = event["api"]
        if api == "HcclChannelAcquire" and event["rc"] == "0":
            channels[event["channel"]] = event
        elif api == "aclrtIpcMemSetAttr" and event["type"] == str(link_type):
            attrs[event["key_id"]].append(event)
        elif api == "aclrtIpcMemImportByKey":
            key = event["key_id"]
            pending = attrs.pop(key, [])
            if event["rc"] == "0":
                imports[event["address"]].append((event, pending))

    rows = []
    for event in events:
        if event["api"] != "HcclChannelGetRemoteMems" or event["rc"] != "0":
            continue
        desc = channels.get(event["channel"], {})
        mode = desc.get("mode", "")
        row = dict(
            peer=desc.get("peer", ""),
            slot=desc.get("arg", ""),
            path_mode=mode,
            channel=event["channel"],
            remote_va=event["address"],
            bytes=event["bytes"],
            key_id="",
            attr="",
            set_rc="",
            flags="",
            import_rc="",
            import_va="",
            status="unmatched",
        )
        candidates = imports.get(event["address"], [])
        if len(candidates) == 1 and desc and event["address"] != "0x0":
            imp, attempts = candidates[0]
            row.update(
                key_id=imp["key_id"],
                flags=imp["arg"],
                import_rc=imp["rc"],
                import_va=imp["address"],
            )
            row["status"] = "no_set_observed"
            if attempts:
                last = attempts[-1]
                row.update(attr=last["arg"], set_rc=last["rc"])
                if any(
                    c is not imp
                    and c["key_id"] == imp["key_id"]
                    and c["api"] in {"aclrtIpcMemSetAttr", "aclrtIpcMemImportByKey"}
                    and int(c["end_ns"]) > int(last["start_ns"])
                    and int(c["start_ns"]) < int(imp["end_ns"])
                    and (c is not last or int(c["end_ns"]) > int(imp["start_ns"]))
                    for c in events
                ):
                    row["status"] = "overlap"
                elif last["rc"] != "0":
                    row["status"] = "set_failed"
                elif mode in ("1", "2") and int(last["arg"]) != int(mode) + 1:
                    row["status"] = "attr_mismatch"
                else:
                    row["status"] = "set_and_import_ok"
        elif len(candidates) > 1:
            row["status"] = "ambiguous_va"
        rows.append(row)
    return rows


def save_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(folder: Path) -> list[str]:
    directory = folder / "ipc"
    directory.mkdir(parents=True, exist_ok=True)
    issues = []
    try:
        driver = json.loads((directory / "driver.json").read_text())
    except (OSError, ValueError) as exc:
        issues.append(f"driver capture: {exc}")
        driver = {}
    all_rows, versions = [], []
    for rank in range(RANKS):
        try:
            info = json.loads((directory / f"rank{rank}.json").read_text())
            with (directory / f"rank{rank}.tsv").open() as events:
                calls = list(csv.DictReader(events, delimiter="\t"))
            rows = mappings(calls, info["access_link_type"])
            names = {Path(p).name.split(".so")[0] for p in info["libraries"]}
            if not names.intersection({"libhccl", "libhcomm", "libhccl_fwk"}):
                issues.append(f"rank {rank}: missing HCCL library identity")
            if not names.intersection({"libruntime", "libacl_rt"}):
                issues.append(f"rank {rank}: missing Runtime library identity")
            labels = {Path(p).parent.name for p in info["files"]}
            labels.update(k for k, v in info["packages"].items() if v.get("version"))
            if driver.get("banner"):
                labels.add("driver")
            if not labels.intersection({"hccl", "hcomm"}):
                issues.append(f"rank {rank}: missing HCCL package version")
            for component in sorted({"runtime", "driver"} - labels):
                issues.append(f"rank {rank}: missing {component} version")
            if not calls:
                issues.append(f"rank {rank}: no calls intercepted")
            for name, meta in info["libraries"].items():
                versions.append(
                    dict(
                        rank=rank,
                        path=name,
                        sha256=meta.get("sha256", ""),
                        error=meta.get("error", ""),
                        **{
                            k: info["packages"].get(k, {}).get("version")
                            for k in COMPONENTS
                        },
                    )
                )
            for row in rows:
                all_rows.append(dict(rank=rank, **row))
            # Report F->A rows separately. In paired mode A requests 1 twice.
            if rank >= RANKS // 2:
                inbound = [r for r in rows if r["peer"] in {"0", "1", "2", "3"}]
                expected = 2 if info["settings"]["paired"] else 1
                for peer in range(RANKS // 2):
                    group = [r for r in inbound if r["peer"] == str(peer)]
                    mode = info["settings"].get("mode")
                    if (
                        len(group) != expected
                        or (
                            expected == 2
                            and (
                                sorted(r["path_mode"] for r in group) != ["1", "2"]
                                or len({r["remote_va"] for r in group}) != 2
                            )
                        )
                        or (mode is not None and group[0]["path_mode"] != str(mode))
                    ):
                        issues.append(
                            f"rank {rank} peer {peer}: missing DG channel or path mode"
                        )
                errors = sorted({r["status"] for r in inbound} - {"set_and_import_ok"})
                if errors:
                    issues.append(f"rank {rank}: {', '.join(errors)}")
            if any(c["rc"] != "0" for c in calls):
                issues.append(f"rank {rank}: nonzero API return, see rank{rank}.tsv")
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            issues.append(f"rank {rank}: {exc}")
    hashes = defaultdict(set)
    for item in versions:
        if item["error"]:
            issues.append(f"rank {item['rank']}: cannot verify {item['path']}")
        hashes[Path(item["path"]).name].add(item["sha256"])
    for name, digests in hashes.items():
        if len(digests) > 1:
            issues.append(f"{name}: multiple loaded binaries")
    save_csv(directory / "mappings.csv", all_rows)
    save_csv(directory / "libraries.csv", versions)
    (directory / "issues.txt").write_text("".join(f"{s}\n" for s in issues))
    print(
        f"IPC trace {directory}: {len(all_rows)} mappings, {len(issues)} issues",
        flush=True,
    )
    return [f"{folder.name}: {s}" for s in issues]


def finish(root: Path) -> None:
    issues = []
    if not any(root.glob("*/ipc")):
        sys.exit("No DG IPC workers started")
    with zipfile.ZipFile(root / "ipc.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in sorted(root.glob("*/ipc")):
            issues.extend(summarize(folder.parent))
            for item in sorted(folder.iterdir()):
                archive.write(item, item.relative_to(root))
    if issues:
        sys.exit(
            "IPC diagnostics incomplete or failed. See ipc.zip and */ipc/issues.txt"
        )


if __name__ == "__main__":
    action, path, *rest = sys.argv[1:]
    if action == "build":
        build(Path(path))
    elif action == "prepare":
        prepare(Path(path))
    elif action == "worker":
        worker(Path(path), rest[0], rest[1:])
    elif action == "finish":
        finish(Path(path))
    else:
        sys.exit(f"Unknown IPC diagnostic action {action}")
