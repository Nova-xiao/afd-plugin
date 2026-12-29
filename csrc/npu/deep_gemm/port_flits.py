# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Per-F physical UB port counters for the A5 DG benchmarks."""

from __future__ import annotations

import csv
import ctypes as ct
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

# A5 8-card host. Count business FLITs only, excluding ACKs and retries.
GROUPS = {"mesh": 7, "p1": 2, "p2": 6}
DIRECTIONS = ("rx", "tx")
SPLIT_TOLERANCE_PP = 5
READERS = 32


def physical_id(device: int) -> int | None:
    acl = ct.CDLL("libascendcl.so")
    for name in ("aclrtGetPhyDevIdByUserDevId", "aclrtGetPhyDevIdByLogicDevId"):
        fn = getattr(acl, name, None)
        if fn is not None:
            fn.argtypes = [ct.c_int32, ct.POINTER(ct.c_int32)]
            physical = ct.c_int32()
            if fn(device, ct.byref(physical)) == 0:
                return physical.value
    return None


def port_map(root: dict, physical: int) -> dict[str, str]:
    cards = [c for c in root["rank_list"] if str(c.get("device_id")) == str(physical)]
    if len(cards) != 1:
        raise ValueError(f"Expected one rootinfo entry for NPU {physical}")
    result = {}
    for level in cards[0]["level_list"]:
        layer = str(level["net_layer"])
        if layer not in ("0", "1"):
            continue
        for addr in level.get("rank_addr_list", []):
            if addr.get("addr_type") != "EID":
                continue
            plane = addr.get("plane_id", level.get("plane_id", ""))
            group = "mesh" if layer == "0" else f"p{plane}"
            ports = addr.get("ports", [])
            for port in ports.split(",") if isinstance(ports, str) else ports:
                port = str(port).strip()
                if port in ("", "d2h"):
                    continue
                if group not in GROUPS or not re.fullmatch(r"\d+/\d+", port):
                    raise ValueError(f"Unexpected {group} port {port}")
                if result.setdefault(port, group) != group:
                    raise ValueError(f"Conflicting assignments for UB port {port}")
    counts = {key: list(result.values()).count(key) for key in GROUPS}
    if counts != GROUPS:
        raise ValueError(f"Expected A5 8-card ports {GROUPS}, got {counts}")
    return result


def counters(output: str) -> dict[str, int]:
    values = {}
    for line in output.splitlines():
        match = re.fullmatch(r"\s*(.*?)[:=\s]+(0[xX][0-9a-fA-F]+|[0-9,]+)\s*", line)
        if not match:
            continue
        label, value = match.groups()
        name = re.sub("[^a-z0-9]", "", label.lower())
        field = re.fullmatch(
            r"(?:manodenpu)?(?:ub)?(rx|tx)(?:busi(?:ness)?|data)(?:pkt|packet)?flits?(?:cnt|count|total|num)?",
            name,
        )
        if field:
            key = field[1]
            if key in values:
                raise ValueError(f"Duplicate {key} FLIT counter")
            values[key] = int(
                value.replace(",", ""), 16 if value.lower().startswith("0x") else 10
            )
    if set(values) != set(DIRECTIONS):
        raise ValueError(
            f"Missing RX/TX business FLIT counters. Output: {output[:1024]}"
        )
    return values


class PortAudit:
    """Read outside the timed loop and defer validation until all ranks finish."""

    def __init__(
        self,
        folder: Path,
        scope: str,
        rank: int,
        device: int,
        mesh: int | None,
        direction: str,
        dispatch: str,
        combine: str,
        *,
        dispatch_p1: int = 0,
        combine_mesh: int = 0,
        combine_p1: int = 0,
    ):
        self.path = folder / "flits" / f"{scope}-r{rank}.json"
        self.device = device
        self.info = dict(
            scope=scope,
            rank=rank,
            physical=None,
            direction=direction,
            dispatch=dispatch,
            combine=combine,
            mesh_aivs=mesh,
            dispatch_p1_aivs=dispatch_p1,
            combine_mesh_aivs=combine_mesh,
            combine_p1_aivs=combine_p1,
            ports={},
            error="",
        )

    def snapshot(self, when: str) -> None:
        for port, data in self.info["ports"].items():
            udie, number = port.split("/")
            proc = subprocess.run(
                [
                    os.getenv("AFD_DG_HCCN_TOOL", "hccn_tool"),
                    "-g",
                    "-stat",
                    "-i",
                    str(self.info["physical"]),
                    "-u",
                    udie,
                    "-p",
                    number,
                ],
                text=True,
                capture_output=True,
                timeout=5,
                check=False,
            )
            if proc.returncode:
                raise ValueError(
                    f"port {port} hccn_tool exited {proc.returncode}: "
                    f"{(proc.stderr or proc.stdout)[:512]}"
                )
            data[when] = counters(proc.stdout)

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            devices = os.getenv("AFD_DG_PORT_DEVICES", "")
            if devices:
                ids = [int(i) for i in devices.split(",")]
                if len(set(ids)) != 8 or len(ids) != 8 or min(ids) < 0:
                    raise ValueError(
                        "AFD_DG_PORT_DEVICES needs 8 unique physical IDs in rank order"
                    )
                physical = ids[self.info["rank"]]
            else:
                physical = physical_id(self.device)
                if physical is None or physical < 0:
                    raise ValueError(
                        "Unknown NPU ID. Set AFD_DG_PORT_DEVICES in union rank order"
                    )
            self.info["physical"] = physical
            path = Path(os.getenv("AFD_DG_ROOTINFO", "/etc/hccl_rootinfo.json"))
            ports = port_map(json.loads(path.read_bytes()), physical)
            self.info["ports"] = {p: dict(group=g) for p, g in ports.items()}
            self.snapshot("before")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.TimeoutExpired,
        ) as exc:
            self.info["error"] = str(exc)

    def finish(self) -> None:
        if not self.info["error"]:
            try:
                self.snapshot("after")
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                self.info["error"] = str(exc)
        self.path.write_text(json.dumps(self.info, indent=2))


def measure(record: dict) -> tuple[dict, list[dict]]:
    ports = []
    totals = {f"{d}_{g}": 0 for d in DIRECTIONS for g in GROUPS}
    for port, sample in record["ports"].items():
        detail = dict(port=port, group=sample["group"])
        for d in DIRECTIONS:
            delta = sample["after"][d] - sample["before"][d]
            if delta < 0:
                raise ValueError(f"Counter reset on {port} {d}")
            detail[f"{d}_flits"] = delta
            totals[f"{d}_{sample['group']}"] += delta
        ports.append(detail)
    for d in DIRECTIONS:
        total = sum(totals[f"{d}_{g}"] for g in GROUPS)
        for group in GROUPS:
            totals[f"{d}_{group}_pct"] = (
                round(100 * totals[f"{d}_{group}"] / total, 3) if total else None
            )
        for detail in ports:
            share = detail[f"{d}_flits"] / total if total else None
            detail[f"{d}_pct"] = round(100 * share, 3) if total else None
    return totals, ports


def summarize_flits(root: Path, audits: list[tuple[Path, str, int]]) -> list[str]:
    """Only isolated, equal-row transfers are eligible for a split-ratio check."""
    rows = []
    by_port = []
    issues = []
    seen = set()
    for folder, scope, rank in audits:
        row = dict(
            run=folder.name, scope=scope, rank=rank, status="unverified", error=""
        )
        try:
            sample = json.loads(
                (folder / "flits" / f"{scope}-r{rank}.json").read_bytes()
            )
            row.update({k: v for k, v in sample.items() if k != "ports"})
            if sample["error"]:
                raise ValueError(sample["error"])
            identity = folder, scope, sample["physical"]
            if identity in seen:
                raise ValueError(f"Repeated physical NPU {identity[-1]}")
            seen.add(identity)
            totals, ports = measure(sample)
            row.update(totals)
            by_port.extend(
                dict(
                    run=folder.name,
                    scope=scope,
                    rank=rank,
                    physical=sample["physical"],
                    **detail,
                )
                for detail in ports
            )
            direction = row["direction"]
            isolated = direction in ("dispatch", "combine")
            sides = (
                ["rx" if direction == "dispatch" else "tx"] if isolated else DIRECTIONS
            )
            if any(row[f"{d}_mesh_pct"] is None for d in sides):
                raise ValueError("No business traffic in the measured direction")
            targets = {}
            if isolated:
                mesh = row["mesh_aivs"]
                # Only an explicit URMA plane selection pins switched endpoints.
                if row.get(direction) == "urma" and "combine_mesh_aivs" in row:
                    if direction == "combine":
                        mesh = row["combine_mesh_aivs"]
                    p1 = row[f"{direction}_p1_aivs"]
                    if mesh is not None:
                        targets = dict(mesh=mesh, p1=p1, p2=READERS - mesh - p1)
                elif mesh is not None:
                    targets = dict(mesh=mesh)
            if targets:
                for group, cores in targets.items():
                    target = 100 * cores / READERS
                    observed = row[f"{sides[0]}_{group}_pct"]
                    row[f"target_{group}_pct"] = target
                    if abs(observed - target) > SPLIT_TOLERANCE_PP or (
                        0 < cores < READERS and observed in (0, 100)
                    ):
                        raise ValueError(
                            f"Observed {group} {observed}%, expected {target}% "
                            f"+/-{SPLIT_TOLERANCE_PP} pp"
                        )
                row["status"] = "matched"
            else:
                row["status"] = "observed"
        except (OSError, KeyError, TypeError, ValueError) as exc:
            row["error"] = str(exc)
            issues.append(f"{folder.name} {scope} rank {rank}: {exc}")
        rows.append(row)
        print(
            "PORT_FLITS",
            scope,
            rank,
            row["status"],
            "Mesh/P1/P2 %",
            *(
                f"{side.upper()}="
                + "/".join(str(row.get(f"{side}_{g}_pct")) for g in GROUPS)
                for side in DIRECTIONS
            ),
            row["error"],
            flush=True,
        )
    with (root / "port_flits.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    with (root / "port_flits_by_port.csv").open("w", newline="") as stream:
        fields = (
            "run",
            "scope",
            "rank",
            "physical",
            "port",
            "group",
            "rx_flits",
            "tx_flits",
            "rx_pct",
            "tx_pct",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(by_port)
    return issues


if __name__ == "__main__":
    root = Path(sys.argv[1])
    expected = []
    for result in sorted(root.glob("*-0.json")):
        if result.stem.startswith(("cp", "fanout")):
            mode = result.stem.split("-")[0]
            for n in json.loads(result.read_bytes())["series"]:
                expected.extend((root, f"{mode}-{n}", rank) for rank in range(4, 8))
    if not expected:
        sys.exit("AFD_DG_PORT_CHECK requires a split or fanout mode")
    errors = summarize_flits(root, expected)
    with zipfile.ZipFile(root / "flits.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in [
            root / "port_flits.csv",
            root / "port_flits_by_port.csv",
            *sorted(root.glob("flits/*.json")),
        ]:
            archive.write(path, path.relative_to(root))
    if errors:
        sys.exit("Incomplete port validation. See port_flits.csv")
