# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Benchmark one-to-many and many-to-one DG and HCCL traffic on eight local 950DTs."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from csrc.npu.deep_gemm import ipc_trace
from csrc.npu.deep_gemm.port_flits import summarize_flits
from tests.npu import dg_comm
from tests.npu.dg_comm import paths
from tests.npu.mega_comm_profile import Profile
from tests.npu.mega_comm_topology import inventory

WORLD = 8
F_RANKS = (4, 5, 6, 7)
MODES = {"aiv": "AIV", "ccu": "CCU_SCHED"}
DG_MODES = {"mte": "MTE", "urma": "URMA", "ccu": "CCU_ROWS", "hybrid": "HYBRID"}
READERS = 32
MESH_SWEEP = (0, 8, 16, 24, READERS)
ROUTES_PER_F = 24576
ROW_BYTES = {"dispatch": 5120 + 160, "combine": 5120 * 2}
MAX_BYTES = 256 << 20
PROFILE_TARGET_BYTES = 80_000_000_000
MAX_REPEATS = 4096
PLAIN_REPEATS = 64
MIN_OVERLAP_PCT = 80
Row = dict[str, str | int | float]


@dataclass(frozen=True)
class Case:
    direction: str
    peers: tuple[int, ...]
    size: int
    mesh_aivs: int | None = None
    combine_p1_aivs: int | None = None
    dispatch_p1_aivs: int = 0
    combine_mesh_aivs: int = 0

    def repeat_count(self, iterations: int, profiled: bool) -> int:
        repeats = iterations or PLAIN_REPEATS
        if profiled and not iterations:
            # Leave enough steady samples for the 50/100 Hz port counters.
            size = self.size
            if self.direction == "duplex":
                size = ROUTES_PER_F * ROW_BYTES["dispatch"]
            target = math.ceil(PROFILE_TARGET_BYTES / (size * len(self.peers)))
            repeats = min(MAX_REPEATS, max(repeats, target))
        return repeats

    def command(self, repeats: int) -> str:
        mask = sum(1 << peer for peer in self.peers)
        return f"{mask} {int(self.direction == 'combine')} {self.size} {repeats}"


def plan(args: argparse.Namespace) -> list[Case]:
    cases: list[Case] = []
    for width in args.active_f:
        peers = F_RANKS[:width]
        groups = itertools.combinations(F_RANKS, width) if args.all_subsets else [peers]
        for group in groups:
            for direction in args.directions:
                if args.mesh_aivs:
                    row = (
                        sum(ROW_BYTES.values())
                        if direction == "duplex"
                        else ROW_BYTES[direction]
                    )
                    reads = (
                        args.mesh_aivs
                        if direction != "combine" or args.combine_transport == "mte"
                        else [None]
                    )
                    writes = args.combine_p1_aivs if direction != "dispatch" else None
                    read_p1 = args.dispatch_p1_aivs if direction != "combine" else 0
                    write_mesh = (
                        args.combine_mesh_aivs if direction != "dispatch" else 0
                    )
                    splits = [(w, write_mesh) for w in (writes or [None])]
                    if write_mesh:
                        splits.insert(
                            0, (0, 0)
                        )  # P2-only control for the same read path
                    cases.extend(
                        Case(direction, group, row * ROUTES_PER_F, m, w, read_p1, wm)
                        for m, (w, wm) in itertools.product(reads, splits)
                    )
                    continue
                sizes = args.bytes_per_peer or [ROW_BYTES[direction] * ROUTES_PER_F]
                cases.extend(Case(direction, group, size) for size in sizes)
    return cases


def combine_planes(rootinfo: Path) -> list[list[dict]]:
    """Resolve the A5 6+2 endpoints without writing raw EIDs to the report."""
    rows, _ = inventory(json.loads(rootinfo.read_bytes()), {}, Counter())
    planes = []
    for rank in range(WORLD):
        pair = []
        for plane, count in (("2", 6), ("1", 2)):
            matches = [
                r
                for r in rows
                if r["physical"] == str(rank)
                and r["layer"] == "1"
                and r["plane"] == plane
                and r["count"] == count
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one {count}-port layer 1 P{plane} on device {rank}"
                )
            pair.append(
                {k: matches[0][k] for k in ("network", "plane", "eid", "ports")}
            )
        if pair[0]["eid"] == pair[1]["eid"] or set(
            pair[0]["ports"].split()
        ).intersection(pair[1]["ports"].split()):
            raise ValueError(f"Overlapping switched endpoints on device {rank}")
        planes.append(pair)
    return planes


def build(root: Path) -> Path:
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("Source the CANN set_env.sh before running this benchmark")
    binary = root / "comm"
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O2",
            "-pthread",
            f"-I{home}/include",
            str(Path(__file__).with_suffix(".cpp")),
            f"-L{home}/lib64",
            "-lhccl",
            "-lhccl_fwk",
            "-lascendcl",
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def execute(binary: Path, folder: Path, mode: str, profile: bool) -> None:
    env = dict(os.environ)
    if mode in DG_MODES.values():
        env.pop("HCCL_OP_EXPANSION_MODE", None)
        env.update(
            TASK_QUEUE_ENABLE="0",
            DG_JIT_CACHE_DIR=str(binary / "cache"),
            HCCL_NPU_SOCKET_PORT_RANGE="auto",
            AFD_DG_FFN_PROFILE="0",
        )
        spec = json.loads((folder / "meta.json").read_text())
        if spec.get("paired_mte"):
            env["HCCL_OP_EXPANSION_MODE"] = "AIV"
            env.pop("HCCL_NPU_SOCKET_PORT_RANGE")
        entry = ["--module"]
        if spec.get("trace_ipc"):
            ipc_trace.prepare(folder)
            entry = [
                str(ipc_trace.HERE),
                "worker",
                str(folder.parent),
                folder.name,
                "-m",
            ]
        env.setdefault("OMP_NUM_THREADS", "1")
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=8",
            *entry,
            "tests.npu.dg_comm.worker",
            str(binary),
            str(folder),
        ]
    else:
        env["HCCL_OP_EXPANSION_MODE"] = mode
        cmd = [str(binary), str(folder / "plan.txt"), str(folder / "events.csv")]
    trace = folder / "trace"
    if profile:
        cmd = [
            "msprof",
            f"--output={trace}",
            "--task-time=on",
            "--ai-core=off",
            "--hccl=on",
            "--sys-io-profiling=on",
            "--sys-io-sampling-freq=100",
            "--sys-interconnection-profiling=on",
            "--sys-interconnection-freq=50",
            *cmd,
        ]
    env.setdefault("HCCL_BUFFSIZE", "1600")
    env.pop("ASCEND_LAUNCH_BLOCKING", None)
    with (folder / "run.log").open("w") as log:
        # Record the actual enum values from the headers used for this build.
        header = Path(env["ASCEND_HOME_PATH"]) / "include/hccl/hccl_rank_graph.h"
        if header.is_file():
            for line in header.read_text(errors="replace").splitlines():
                if line.strip().startswith("COMM_TOPO_") and "=" in line:
                    print(line.split("//", 1)[0].strip(), file=log)
        print(" ".join(cmd), file=log, flush=True)
        subprocess.run(
            cmd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1800,
        )
        if profile and not any(trace.rglob("ub_*.csv")):
            for session in trace.glob("PROF_*"):
                if session.is_dir():
                    subprocess.run(
                        ["msprof", "--export=on", f"--output={session}"],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=900,
                        check=False,
                    )


def write_csv(path: Path, rows: list[Row]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def payloads(entry: dict) -> list[Case]:
    # A duplex launch has one measured duration. Keep each direction's own
    # bytes and port counters, never charge the sum to a single direction.
    case = Case(**entry)
    if case.direction != "duplex":
        return [case]
    if case.size != ROUTES_PER_F * sum(ROW_BYTES.values()):
        raise ValueError("Invalid duplex payload")
    return [
        Case(
            d,
            case.peers,
            ROUTES_PER_F * size,
            case.mesh_aivs,
            case.combine_p1_aivs,
            case.dispatch_p1_aivs,
            case.combine_mesh_aivs,
        )
        for d, size in ROW_BYTES.items()
    ]


def summarize(folder: Path, peak: float) -> tuple[list[Row], list[Row], list[Row]]:
    spec = json.loads((folder / "meta.json").read_text())
    profile = Profile(folder / "trace")
    one_sided = spec["mode"] in DG_MODES.values()
    timings: dict[tuple[int, int], dict[int, dict[str, str]]] = defaultdict(dict)
    with (folder / "events.csv").open() as f:
        for event in csv.DictReader(f):
            key = (int(event["case"]), int(event["round"]))
            rank = int(event["rank"])
            if rank in timings[key]:
                raise ValueError(f"Repeated rank {rank} at {key}")
            timings[key][rank] = event
    if len(timings) != len(spec["cases"]) * spec["rounds"]:
        raise ValueError("Incomplete or extra timing windows")
    results: list[Row] = []
    ports: list[Row] = []
    samples: list[Row] = []
    for index, case in (
        (i, payload)
        for i, entry in enumerate(spec["cases"])
        for payload in payloads(entry)
    ):
        width = len(case.peers)
        repeats = spec["repeats"][index]
        total = repeats * width * case.size
        ident: Row = dict(
            requested=spec["mode"],
            dispatch_transport=spec.get("dispatch_transport", ""),
            combine_transport=spec.get(
                "combine_transport", "urma" if spec["mode"] == "HYBRID" else ""
            ),
            paired_mte=spec.get("paired_mte", False),
            run=folder.name,
            case=index,
            test=spec["cases"][index]["direction"],
            direction=case.direction,
            mesh_aivs=case.mesh_aivs if case.mesh_aivs is not None else "",
            switched_aivs=READERS - case.mesh_aivs
            if case.mesh_aivs is not None
            else "",
            dispatch_p1_aivs=case.dispatch_p1_aivs,
            dispatch_p2_aivs=READERS - case.mesh_aivs - case.dispatch_p1_aivs
            if case.mesh_aivs is not None and spec.get("dispatch_transport") == "urma"
            else "",
            combine_mesh_aivs=case.combine_mesh_aivs,
            combine_p1_aivs=case.combine_p1_aivs
            if case.combine_p1_aivs is not None
            else "",
            combine_p2_aivs=READERS - case.combine_p1_aivs - case.combine_mesh_aivs
            if case.combine_p1_aivs is not None
            else "",
            active_f=width,
            peers="+".join(map(str, case.peers)),
            bytes_per_peer=case.size,
            repeats=repeats,
        )
        if "path" in spec:
            ident["path"] = spec["path"]
            ident["ipc_mode"] = spec["ipc_mode"] if spec["ipc_mode"] is not None else ""
        times = []
        overlaps = []
        spans_us = []
        windows = []
        for step in range(1, spec["rounds"] + 1):
            ranks = timings[index, step]
            active = tuple(case.peers) if one_sided else (0, *case.peers)
            if set(ranks) != (set(active) if one_sided else set(range(WORLD))):
                raise ValueError(f"Missing ranks for case {index}, round {step}")
            durations = {r: float(event["ms"]) for r, event in ranks.items()}
            if not all(math.isfinite(ms) and ms > 0 for ms in durations.values()):
                raise ValueError("Bad device timing")
            start = max(int(ranks[r]["start_us"]) for r in active)
            end = min(int(ranks[r]["end_us"]) for r in active)
            if end <= start:
                raise ValueError("Non-overlapping communication windows")
            span = max(int(ranks[r]["end_us"]) for r in active) - min(
                int(ranks[r]["start_us"]) for r in active
            )
            spans_us.append(span)
            overlaps.append(100 * (end - start) / span)
            windows.append((start, end))
            times.append(max(durations[r] for r in active))
            samples.append(
                dict(
                    **ident,
                    round=step,
                    max_ms=times[-1],
                    overlap_pct=round(overlaps[-1], 2),
                    wall_GB_s=round(total / (span * 1000), 3),
                    slow_rank=max(active, key=durations.__getitem__),
                    payload_GB_s=round(total / (times[-1] * 1e6), 3),
                )
            )
        bandwidth = total / (statistics.mean(times) * 1e6)
        evidence, details = profile.measure(
            windows, case.direction, case.peers, peak, one_sided=one_sided
        )
        for detail in details:
            ports.append({**ident, **detail})
        results.append(
            dict(
                **ident,
                min_overlap_pct=round(min(overlaps), 2),
                wall_GB_s=round(total / (statistics.mean(spans_us) * 1000), 3),
                mean_us=round(statistics.mean(times) * 1000 / repeats, 3),
                spread_pct=round(
                    100 * statistics.pstdev(times) / statistics.mean(times), 2
                ),
                payload_GB_s=round(bandwidth, 3),
                per_peer_GB_s=round(bandwidth / width, 3),
                **evidence,
            )
        )
    return results, ports, samples


def compare_hybrid(results: list[Row]) -> list[Row]:
    """Pair the same peers and split within one profiled or plain run."""
    solo = {}
    reads = {}
    writes = {}
    for row in results:
        if row["requested"] != "HYBRID":
            continue
        key = (
            row["run"],
            row["peers"],
            row["mesh_aivs"],
            row["combine_p1_aivs"],
            row["dispatch_p1_aivs"],
            row["combine_mesh_aivs"],
        )
        if row["test"] != "duplex":
            solo[key, row["test"]] = row
        elif row["direction"] == "dispatch":
            reads[key] = row
        else:
            writes[key] = row
    comparisons = []
    for key, read in reads.items():
        run, peers, mesh, p1, read_p1, write_direct = key
        one_read = solo.get(((run, peers, mesh, "", read_p1, 0), "dispatch"))
        write_mesh = mesh if read.get("combine_transport") == "mte" else ""
        one_write = solo.get(((run, peers, write_mesh, p1, 0, write_direct), "combine"))
        if not one_read or not one_write:
            continue
        time_us = float(read["mean_us"])
        read_us = float(one_read["mean_us"])
        write_us = float(one_write["mean_us"])
        comparisons.append(
            dict(
                run=run,
                dispatch_transport=read["dispatch_transport"],
                combine_transport=read.get("combine_transport", "urma"),
                peers=peers,
                mesh_aivs=mesh,
                switched_aivs=read["switched_aivs"],
                dispatch_p1_aivs=read_p1,
                dispatch_p2_aivs=read["dispatch_p2_aivs"],
                combine_mesh_aivs=write_direct,
                combine_p1_aivs=p1,
                combine_p2_aivs=read["combine_p2_aivs"],
                dispatch_us=read_us,
                combine_us=write_us,
                duplex_us=time_us,
                dispatch_GB_s=one_read["payload_GB_s"],
                combine_GB_s=one_write["payload_GB_s"],
                duplex_dispatch_GB_s=read["payload_GB_s"],
                duplex_combine_GB_s=writes[key]["payload_GB_s"],
                serial_over_duplex=round((read_us + write_us) / time_us, 4),
                duplex_over_slower=round(time_us / max(read_us, write_us), 4),
                min_overlap_pct=min(
                    one_read["min_overlap_pct"],
                    one_write["min_overlap_pct"],
                    read["min_overlap_pct"],
                ),
            )
        )
    return comparisons


def compare_planes(results: list[Row]) -> list[Row]:
    """Compare the same payload and read path against all writes on P2."""
    cases = [
        r for r in results if r["combine_p1_aivs"] != "" and r["direction"] == "combine"
    ]

    def key(row: Row) -> tuple:
        return (
            row["run"],
            row["peers"],
            row["test"],
            row["mesh_aivs"],
            row["dispatch_p1_aivs"],
        )

    controls = {
        key(r): r
        for r in cases
        if r["combine_p1_aivs"] == 0 and not r["combine_mesh_aivs"]
    }
    comparisons = []
    for row in cases:
        baseline = controls[key(row)]
        t0, t = float(baseline["mean_us"]), float(row["mean_us"])
        comparisons.append(
            dict(
                run=row["run"],
                dispatch_transport=row["dispatch_transport"],
                peers=row["peers"],
                test=row["test"],
                mesh_aivs=row["mesh_aivs"],
                dispatch_p1_aivs=row["dispatch_p1_aivs"],
                dispatch_p2_aivs=row["dispatch_p2_aivs"],
                combine_mesh_aivs=row["combine_mesh_aivs"],
                combine_p1_aivs=row["combine_p1_aivs"],
                combine_p2_aivs=row["combine_p2_aivs"],
                p2_only_us=t0,
                elapsed_us=t,
                time_saved_pct=round(100 * (1 - t / t0), 2),
                p2_only_GB_s=baseline["payload_GB_s"],
                combine_GB_s=row["payload_GB_s"],
                bandwidth_gain_pct=round(100 * (t0 / t - 1), 2),
                min_overlap_pct=min(
                    baseline["min_overlap_pct"], row["min_overlap_pct"]
                ),
            )
        )
    return comparisons


def report(root: Path, peak: float) -> bool:
    results: list[Row] = []
    ports: list[Row] = []
    samples: list[Row] = []
    issues = []
    audits: list[tuple[Path, str, int]] = []
    for folder in sorted(root.glob("*/meta.json")):
        directory = folder.parent
        spec = json.loads(folder.read_text())
        if spec.get("trace_ipc"):
            issues.extend(ipc_trace.summarize(directory))
        if spec.get("check_ports"):
            audits.extend(
                (directory, f"case-{i}", rank)
                for i, case in enumerate(spec["cases"])
                for rank in case["peers"]
            )
        if not (directory / "complete").is_file():
            issues.append(f"{directory.name}: execution incomplete, see run.log")
            continue
        try:
            rows, detail, rounds = summarize(directory, peak)
        except (OSError, ValueError, KeyError, csv.Error) as exc:
            issues.append(f"{directory.name}: {exc}")
            continue
        results.extend(rows)
        ports.extend(detail)
        samples.extend(rounds)
        for row in rows:
            label = ""
            if row["mesh_aivs"] != "":
                mesh = row["mesh_aivs"]
                label = f" {row['test']} Mesh/switched={mesh}/{row['switched_aivs']}"
                if row["dispatch_p2_aivs"] != "":
                    p1, p2 = row["dispatch_p1_aivs"], row["dispatch_p2_aivs"]
                    label = f" {row['test']} read Mesh/P1/P2={mesh}/{p1}/{p2}"
            if row["combine_p1_aivs"] != "":
                p1, p2 = row["combine_p1_aivs"], row["combine_p2_aivs"]
                label += f" write Mesh/P1/P2={row['combine_mesh_aivs']}/{p1}/{p2}"
            print(
                f"{row['run']}{label} {row['direction']} F={row['peers']} "
                f"{row['bytes_per_peer']} B/peer  {row['payload_GB_s']} GB/s  "
                f"observed={row['observed']}  A0 UB={row['a0_ub_GB_s'] or 'n/a'} GB/s",
                flush=True,
            )
            if (
                row["requested"] in DG_MODES.values()
                and float(row["min_overlap_pct"]) < MIN_OVERLAP_PCT
            ):
                issues.append(
                    f"{row['run']} case {row['case']}: low F overlap. "
                    "Check rank start times and durations in events.csv"
                )
            if directory.name.endswith("-profile"):
                expected = (
                    "CCU" if row["requested"] in ("CCU_SCHED", "CCU_ROWS") else "AIV"
                )
                if (
                    row["observed"] != expected
                    or row["a0_ub_GB_s"] == ""
                    or row["f_ub_GB_s"] == ""
                ):
                    issues.append(
                        f"{row['run']} case {row['case']}: check engine or UB sampling"
                    )
    if not results and not issues:
        raise RuntimeError("No runs found. Check the path to RUN_DIR.")
    if audits:
        issues.extend(summarize_flits(root, audits))
    write_csv(root / "summary.csv", results)
    write_csv(root / "ports.csv", ports)
    write_csv(root / "rounds.csv", samples)
    if any(r["requested"] == "HYBRID" for r in results):
        write_csv(root / "hybrid.csv", compare_hybrid(results))
    planes = compare_planes(results)
    if planes:
        write_csv(root / "combine_planes.csv", planes)
    if any(r.get("path") for r in results):
        write_csv(root / "paths.csv", paths.compare(root, results, ports, issues))
    (root / "issues.txt").write_text("".join(msg + "\n" for msg in issues))
    with zipfile.ZipFile(root / "report.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for pattern in (
            "*.csv",
            "*.txt",
            "build.log",
            "*/meta.json",
            "*/complete",
            "*/flits/*.json",
            "*/ipc/*",
            "*/plan.txt",
            "*/events.csv",
            "*/routes.csv",
            "*/run.log",
        ):
            for path in root.glob(pattern):
                archive.write(path, path.relative_to(root))
    print(f"Report: {root / 'report.zip'}", flush=True)
    if issues:
        print(f"{len(issues)} issues, see {root / 'issues.txt'}")
    return not issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New run directory")
    parser.add_argument(
        "--report", type=Path, help="Reparse existing results without NPUs"
    )
    parser.add_argument(
        "--suite",
        choices=["collective", "dg"],
        default="collective",
        help="Sparse HCCL AlltoAllV or one-sided DG row transfers",
    )
    parser.add_argument(
        "--engines", nargs="+", choices=sorted(MODES.keys() | DG_MODES.keys())
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        choices=list(paths.PORT_COUNTS),
        help="Match DG MTE and URMA endpoints. Compare IPC modes on switched paths.",
    )
    parser.add_argument(
        "--ccu-layer-index",
        type=int,
        choices=[0, 1],
        help="DG CCU network layer index (default 1)",
    )
    parser.add_argument(
        "--active-f", nargs="+", type=int, choices=range(1, 5), default=[1, 2, 3, 4]
    )
    parser.add_argument("--directions", nargs="+", choices=[*ROW_BYTES, "duplex"])
    parser.add_argument(
        "--dispatch-transport",
        choices=("mte", "urma"),
        help="One transport for all Dispatch paths in --engines hybrid (default urma)",
    )
    parser.add_argument(
        "--combine-transport",
        choices=("mte", "urma"),
        help="Hybrid Combine (default urma). MTE follows the paired MTE read mapping.",
    )
    parser.add_argument(
        "--trace-ipc",
        action="store_true",
        help="Trace worker libraries, UB_MEM channels and IPC mappings for DG MTE.",
    )
    parser.add_argument(
        "--check-ports",
        action="store_true",
        help="Read UB business FLITs per active F outside timed rounds.",
    )
    parser.add_argument(
        "--mesh-aivs",
        "--dispatch-mesh-aivs",
        type=int,
        nargs="+",
        choices=range(READERS + 1),
        help="Primary AIV1s per F. URMA splits remaining readers between P1 and P2.",
    )
    parser.add_argument(
        "--dispatch-p1-aivs",
        type=int,
        default=0,
        choices=range(READERS + 1),
        help="URMA readers on P1 per F. Remaining non-Mesh readers use P2.",
    )
    parser.add_argument(
        "--combine-mesh-aivs",
        type=int,
        default=0,
        choices=range(READERS + 1),
        help="URMA writers on direct links per F. Remaining writers use CLOSE.",
    )
    parser.add_argument(
        "--combine-p1-aivs",
        type=int,
        nargs="+",
        choices=range(READERS + 1),
        help="URMA P1 writers per F. Adds a P2-only control.",
    )
    parser.add_argument(
        "--rootinfo",
        type=Path,
        default=Path("/etc/hccl_rootinfo.json"),
        help="Local endpoint inventory for --engines hybrid or --paths",
    )
    parser.add_argument(
        "--all-subsets", action="store_true", help="Sweep all subsets of F4..F7"
    )
    parser.add_argument(
        "--bytes-per-peer", type=int, nargs="+", help="Override per-direction payload"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iterations", type=int, help="Calls per round (default auto)")
    parser.add_argument(
        "--peak-gb-s",
        type=float,
        default=0,
        help="Known A0 one-way port capacity in GB/s",
    )
    parser.add_argument("--profile", choices=["both", "only", "off"], default="both")
    parser.add_argument(
        "--plan-only", action="store_true", help="Show the matrix without using NPUs"
    )
    args = parser.parse_args()
    if not math.isfinite(args.peak_gb_s) or args.peak_gb_s < 0:
        parser.error("invalid peak bandwidth")
    if args.report:
        return int(not report(args.report.resolve(), args.peak_gb_s))
    dg = args.suite == "dg"
    modes = DG_MODES if dg else MODES
    if args.paths:
        args.engines = args.engines or ["mte", "urma"]
        if not dg or not set(args.engines) <= {"mte", "urma"}:
            parser.error("--paths requires --suite dg with mte and/or urma")
    args.engines = args.engines or [e for e in modes if e != "hybrid"]
    if not set(args.engines).issubset(modes):
        parser.error(f"--suite {args.suite} accepts --engines {' '.join(modes)}")
    hybrid = "hybrid" in args.engines
    if args.check_ports and (not dg or not hybrid):
        parser.error("--check-ports requires --suite dg --engines hybrid")
    if args.combine_transport and not hybrid:
        parser.error("--combine-transport requires --engines hybrid")
    if args.dispatch_transport and not hybrid:
        parser.error("--dispatch-transport requires --engines hybrid")
    if hybrid:
        args.dispatch_transport = args.dispatch_transport or "urma"
        args.combine_transport = args.combine_transport or "urma"
        if args.combine_transport == "mte" and (
            args.dispatch_transport != "mte" or args.combine_p1_aivs
        ):
            parser.error(
                "MTE writes require --dispatch-transport mte and no P1 writers"
            )
    if hybrid and len(args.engines) != 1:
        parser.error("Run --engines hybrid alone. It uses a dedicated Mesh mapping")
    args.directions = args.directions or (
        ["dispatch", "combine", "duplex"] if hybrid else list(ROW_BYTES)
    )
    if not hybrid and ("duplex" in args.directions or args.mesh_aivs):
        parser.error("duplex and --mesh-aivs require --suite dg --engines hybrid")
    if (
        hybrid
        and args.combine_transport != "mte"
        and args.directions == ["combine"]
        and args.mesh_aivs
    ):
        parser.error("--mesh-aivs needs dispatch or duplex")
    if args.combine_p1_aivs and (not hybrid or args.directions == ["dispatch"]):
        parser.error(
            "--combine-p1-aivs requires --engines hybrid with combine or duplex"
        )
    if args.dispatch_p1_aivs and (
        not hybrid
        or args.dispatch_transport != "urma"
        or args.directions == ["combine"]
    ):
        parser.error("--dispatch-p1-aivs needs hybrid URMA Dispatch")
    if args.combine_mesh_aivs and (
        not hybrid
        or args.combine_transport != "urma"
        or args.directions == ["dispatch"]
    ):
        parser.error("--combine-mesh-aivs needs hybrid URMA Combine")
    if hybrid:
        args.mesh_aivs = args.mesh_aivs or (
            [0] if args.dispatch_p1_aivs else list(MESH_SWEEP)
        )
        if max(args.mesh_aivs) + args.dispatch_p1_aivs > READERS:
            parser.error("Dispatch Mesh + P1 exceeds 32 AIV1s")
        if args.combine_mesh_aivs:
            args.combine_p1_aivs = args.combine_p1_aivs or [0]
        if max(args.combine_p1_aivs or [0]) + args.combine_mesh_aivs > READERS:
            parser.error("Combine Mesh + P1 exceeds 32 AIV1s")
    if args.ccu_layer_index is not None and not (dg and "ccu" in args.engines):
        parser.error("--ccu-layer-index requires --suite dg with ccu")
    if dg and args.bytes_per_peer:
        parser.error("DG uses the fixed 16K routed workload. Omit --bytes-per-peer")
    if not 1 <= args.warmup <= MAX_REPEATS or not 1 <= args.rounds <= 100:
        parser.error("warmup must be in 1..4096 and rounds in 1..100")
    if args.iterations is not None and not 1 <= args.iterations <= MAX_REPEATS:
        parser.error("iterations must be in 1..4096")
    for values in (
        args.engines,
        args.paths or [],
        args.active_f,
        args.directions,
        args.mesh_aivs or [],
        args.combine_p1_aivs or [],
        args.bytes_per_peer or [],
    ):
        if len(values) != len(set(values)):
            parser.error("duplicate test parameter")
    if any(not 1 <= b <= MAX_BYTES for b in args.bytes_per_peer or []):
        parser.error("each payload must be between 1 byte and 256 MiB")
    if args.combine_p1_aivs and not args.combine_mesh_aivs:
        args.combine_p1_aivs = sorted(set(args.combine_p1_aivs) | {0})
    cases = plan(args)
    if args.trace_ipc and not (
        dg
        and (
            "mte" in args.engines
            or (
                hybrid
                and args.dispatch_transport == "mte"
                and any(c.mesh_aivs is not None for c in cases)
            )
        )
    ):
        parser.error("--trace-ipc requires DG MTE or a hybrid MTE split")
    matrix = paths.matrix(args.engines, args.paths)
    if args.plan_only:
        preview = dict(
            suite=args.suite,
            engines=args.engines,
            cases=[asdict(c) for c in cases],
        )
        if args.trace_ipc:
            preview["trace_ipc"] = True
        if hybrid:
            preview["dispatch_transport"] = args.dispatch_transport
            preview["combine_transport"] = args.combine_transport
            preview["check_ports"] = args.check_ports
        if args.paths:
            preview["runs"] = [dict(engine=e, path=p, ipc_mode=m) for e, p, m in matrix]
        print(json.dumps(preview, indent=2))
        return 0
    planes = (
        combine_planes(args.rootinfo)
        if args.combine_p1_aivs or args.dispatch_p1_aivs
        else None
    )
    cards = (
        inventory(json.loads(args.rootinfo.read_bytes()), {}, Counter())[0]
        if args.paths
        else []
    )
    if args.output:
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        Path("build").mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="comm.", dir="build")).resolve()
    print(f"RUN_DIR={root}", flush=True)
    if args.trace_ipc:
        ipc_trace.build(root)
    binary = (
        dg_comm.build(
            root,
            args.engines,
            args.directions,
            matched_paths=bool(args.paths),
            dispatch_transport=args.dispatch_transport or "urma",
            combine_transport=args.combine_transport or "urma",
        )
        if dg
        else build(root)
    )
    runs = {"both": [False, True], "only": [True], "off": [False]}[args.profile]
    for profiled in runs:
        for engine, path, ipc_mode in matrix:
            label = f"{engine}-{path}" if path else engine
            if ipc_mode is not None:
                label += f"-ipc{ipc_mode}"
            folder = root / f"{label}-{'profile' if profiled else 'plain'}"
            folder.mkdir()
            repeats = [c.repeat_count(args.iterations or 0, profiled) for c in cases]
            lines = [
                f"{c.direction} {','.join(map(str, c.peers))} "
                f"{c.mesh_aivs} {c.combine_p1_aivs} "
                f"{c.dispatch_p1_aivs} {c.combine_mesh_aivs} {n}"
                if hybrid
                else c.command(n)
                for c, n in zip(cases, repeats, strict=True)
            ]
            (folder / "plan.txt").write_text(
                f"{args.warmup} {args.rounds}\n" + "\n".join(lines) + "\n"
            )
            meta = dict(
                mode=modes[engine],
                warmup=args.warmup,
                ccu_layer_index=1
                if args.ccu_layer_index is None
                else args.ccu_layer_index,
                rounds=args.rounds,
                cases=[asdict(c) for c in cases],
                repeats=repeats,
                hccl_buffsize=os.environ.get("HCCL_BUFFSIZE", "1600"),
            )
            if hybrid:
                meta.update(
                    dispatch_transport=args.dispatch_transport,
                    combine_transport=args.combine_transport,
                    paired_mte=args.dispatch_transport == "mte"
                    and any(c.mesh_aivs is not None for c in cases),
                    check_ports=args.check_ports,
                    rootinfo=str(args.rootinfo.resolve()),
                )
            if args.trace_ipc and engine in ("mte", "hybrid"):
                meta["trace_ipc"] = True
            if planes:
                meta["combine_planes"] = planes
            if path:
                meta.update(
                    path=path,
                    ipc_mode=ipc_mode,
                    endpoints=paths.endpoint_inventory(cards, path),
                )
            (folder / "meta.json").write_text(json.dumps(meta, indent=2))
            print(f"Starting {folder.name}", flush=True)
            if profiled and not shutil.which("msprof"):
                print("msprof unavailable. Use --profile off for event timings only.")
                continue
            try:
                if dg and engine == "ccu" and not (binary / "ccu.so").is_file():
                    (folder / "run.log").write_text(
                        "CCU build failed. See build.log.\n"
                    )
                    continue
                execute(binary, folder, modes[engine], profiled)
            except (subprocess.SubprocessError, OSError) as exc:
                print(f"{exc}. See {folder / 'run.log'}", flush=True)
                continue
            (folder / "complete").touch()
    return int(not report(root, args.peak_gb_s))


if __name__ == "__main__":
    raise SystemExit(main())
