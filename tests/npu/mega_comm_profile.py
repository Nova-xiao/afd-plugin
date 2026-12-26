# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Read msprof task and UB port records from the standalone bandwidth sweep."""

from __future__ import annotations

import csv
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

# Drop both boundary intervals of the 50/100 Hz port sampling streams.
MARGIN_US = 25_000
MIN_SAMPLES = 3
Row = dict[str, str | int | float]
Window = tuple[int, int]


def records(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        reader.fieldnames = [
            re.sub("[^a-z0-9]", "", col.lower()) for col in reader.fieldnames or ()
        ]
        yield from reader


def task_engine(row: dict[str, str]) -> str:
    kind = row.get("kerneltype", "") + " " + row.get("tasktype", "")
    kind = kind.upper().replace("_", "")
    if "CCU" in kind:
        return "CCU"
    if "dg_comm_rows" in row.get("opname", "").lower() and "MIX" in kind:
        return "AIV"
    if "AIVEC" in kind or "KERNELAIV" in kind or kind.strip() == "AIV":
        return "AIV"
    if "AICPU" in kind:
        return "AICPU"
    return ""


class Profile:
    def __init__(self, trace: Path):
        self.tasks: dict[int, list[tuple[float, str]]] = defaultdict(list)
        self.ports: dict[tuple[int, int], dict[float, tuple[float, float]]] = (
            defaultdict(dict)
        )
        for path in sorted(trace.rglob("*.csv")):
            if path.name.startswith("ub_"):
                self.read_ports(path)
            elif path.name.startswith(("task_time_", "op_summary_", "ccu_mission_")):
                self.read_tasks(path)

    def read_tasks(self, path: Path) -> None:
        for row in records(path):
            engine = "CCU" if path.name.startswith("ccu_mission_") else task_engine(row)
            if not engine:
                continue
            try:
                rank = int(row["deviceid"])
                when = float(
                    next(
                        row[k]
                        for k in (
                            "taskstartus",
                            "taskstarttimeus",
                            "instructionstarttimeus",
                        )
                        if row.get(k)
                    )
                )
            except (KeyError, StopIteration, TypeError, ValueError):
                continue
            self.tasks[rank].append((when, engine))

    def read_ports(self, path: Path) -> None:
        for row in records(path):
            try:
                key = int(row["deviceid"]), int(row["portid"])
                when = float(row.get("timestampus") or row["timestamp"])
                tx = float(row["ubtxportbandwidthmbs"])
                rx = float(row["ubrxportbandwidthmbs"])
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(v) and v >= 0 for v in (when, tx, rx)):
                continue
            samples = self.ports[key]
            if when in samples and samples[when] != (tx, rx):
                raise ValueError(f"Conflicting UB samples at {key}, {when} in {path}")
            samples[when] = (tx, rx)

    def measure(
        self,
        windows: list[Window],
        direction: str,
        peers: tuple[int, ...],
        peak: float,
        *,
        one_sided: bool = False,
    ) -> tuple[Row, list[Row]]:
        # One-sided tasks run only on F. A0 still contributes port counters.
        ranks = (0, *peers)
        observed = set()
        for rank in peers if one_sided else ranks:
            for start, end in windows:
                engines = {name for t, name in self.tasks[rank] if start <= t <= end}
                observed.update(engines or {"unverified"})

        details: list[Row] = []
        totals: dict[int, float] = defaultdict(float)
        invalid = set()
        for (rank, port), samples in sorted(self.ports.items()):
            if rank not in ranks:
                continue
            counts = []
            selected = []
            for start, end in windows:
                points = [
                    point
                    for t, point in samples.items()
                    if start + MARGIN_US <= t <= end - MARGIN_US
                ]
                counts.append(len(points))
                selected.extend(points)
            if min(counts) < MIN_SAMPLES:
                invalid.add(rank)
                continue
            tx = statistics.mean(x[0] for x in selected) / 1000
            rx = statistics.mean(x[1] for x in selected) / 1000
            source = rank == 0 if direction == "dispatch" else rank != 0
            totals[rank] += tx if source else rx
            details.append(
                dict(
                    rank=rank,
                    port=port,
                    samples=len(selected),
                    tx_GB_s=round(tx, 4),
                    rx_GB_s=round(rx, 4),
                )
            )
        a0 = totals.get(0, 0) if 0 not in invalid else 0
        complete = all(totals.get(r, 0) > 0 and r not in invalid for r in peers)
        return dict(
            observed="+".join(sorted(observed)),
            a0_ub_GB_s=round(a0, 3) if a0 else "",
            f_ub_GB_s=round(sum(totals[r] for r in peers), 3) if complete else "",
            peak_GB_s=peak or "",
            a0_peak_pct=round(a0 * 100 / peak, 2) if peak and a0 else "",
        ), details
