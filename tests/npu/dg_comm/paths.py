# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DG link selection and comparisons for isolated one-sided tests."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

Row = dict[str, str | int | float]
WORLD = 8
PORT_COUNTS = {"mesh": 1, "p2": 6, "p1": 2}


def matrix(
    engines: list[str], paths: list[str] | None
) -> list[tuple[str, str, int | None]]:
    if not paths:
        return [(e, "", None) for e in engines]
    # Test the IPC policy on the identical pair of switched endpoints.
    # One-hop direct links provide the independent single-port control.
    runs: list[tuple[str, str, int | None]] = []
    for path in paths:
        for engine in engines:
            if engine == "urma":
                runs.append((engine, path, None))
            else:
                modes = (1,) if path == "mesh" else (0, 1, 2)
                runs.extend((engine, path, mode) for mode in modes)
    return runs


def endpoint_inventory(cards: list[dict], path: str) -> list[dict]:
    layer = "0" if path == "mesh" else "1"
    return [
        {k: card[k] for k in ("physical", "eid", "ports", "plane", "layer")}
        for card in cards
        if card["layer"] == layer
        and card["count"] == PORT_COUNTS[path]
        and (path == "mesh" or card["plane"] == path[1:])
    ]


def select_links(spec: dict, rank: int, candidates: list[tuple]) -> list[dict]:
    """Match endpoint hashes, never infer a plane from the link ordinal."""
    engine = spec["mode"].lower()
    direct = spec["path"] == "mesh"
    endpoints = {(int(e["physical"]), e["eid"]): e["ports"] for e in spec["endpoints"]}
    selected = {}
    for peer, order, protocol, hop, local, remote in candidates:
        if protocol != engine or hop < 1 or (hop == 1) != direct:
            continue
        src = hashlib.sha256(local).hexdigest()[:12]
        dst = hashlib.sha256(remote).hexdigest()[:12]
        if (rank, src) not in endpoints or (peer, dst) not in endpoints:
            continue
        if peer in selected:
            raise ValueError(f"Ambiguous {engine} links {rank}->{peer}")
        selected[peer] = dict(
            rank=rank,
            peer=peer,
            path=spec["path"],
            layer=int(not direct),
            protocol="UB_MEM" if engine == "mte" else "UBC_CTP",
            order=order,
            hop=hop,
            src=src,
            dst=dst,
            src_ports=endpoints[rank, src],
            dst_ports=endpoints[peer, dst],
            ipc_mode=spec["ipc_mode"] if engine == "mte" else "",
        )
    missed = set(range(WORLD)) - {rank} - set(selected)
    if missed:
        raise ValueError(
            f"No {spec['path']} {engine} link from rank {rank} to {sorted(missed)}. "
            "Check the rank graph, rootinfo and physical device order."
        )
    return list(selected.values())


def check_pairs(links: list[dict]) -> None:
    pairs = {(r["rank"], r["peer"]): (r["src"], r["dst"]) for r in links}
    for (rank, peer), endpoints in pairs.items():
        if pairs.get((peer, rank)) != endpoints[::-1]:
            raise ValueError(f"Nonreciprocal endpoints for {rank} and {peer}")


# Ignore low-rate control traffic when comparing two msprof samples.
# Port identifiers are compared within each device, not against die/port names.
MIN_PORT_SHARE = 0.01


def active_ports(row: Row, samples: list[Row]) -> dict[int, list[int]]:
    if not row["a0_ub_GB_s"] or not row["f_ub_GB_s"]:
        return {}
    by_rank: dict[int, dict[int, float]] = defaultdict(dict)
    for sample in samples:
        rank = int(sample["rank"])
        tx = (row["direction"] == "dispatch") == (rank == 0)
        by_rank[rank][int(sample["port"])] = float(
            sample["tx_GB_s"] if tx else sample["rx_GB_s"]
        )
    selected = {}
    for rank, rates in by_rank.items():
        threshold = MIN_PORT_SHARE * sum(rates.values())
        if threshold > 0:
            selected[rank] = sorted(p for p, v in rates.items() if v >= threshold)
    return selected


def compare(
    root: Path, results: list[Row], ports: list[Row], issues: list[str]
) -> list[Row]:
    """Keep event-only measurements separate from profiled port evidence."""
    samples: dict[tuple, list[Row]] = defaultdict(list)
    for port in ports:
        samples[port["run"], port["case"]].append(port)
    routes = {}
    groups: dict[tuple, dict[str, Row]] = defaultdict(dict)
    for r in results:
        if not r.get("path"):
            continue
        run = str(r["run"])
        if run not in routes:
            try:
                with (root / run / "routes.csv").open(newline="") as f:
                    routes[run] = {
                        int(x["rank"]): (x["src"], x["dst"])
                        for x in csv.DictReader(f)
                        if x["peer"] == "0"
                    }
            except (OSError, ValueError, KeyError, csv.Error) as exc:
                routes[run] = {}
                issues.append(f"{run}: invalid routes.csv: {exc}")
        key = (
            run.rsplit("-", 1)[1],
            r["path"],
            r["peers"],
            r["direction"],
            r["bytes_per_peer"],
            r["repeats"],
        )
        label = (
            "urma"
            if r["requested"] == "URMA"
            else ("default", "single", "multi")[int(r["ipc_mode"])]
        )
        groups[key][label] = r

    comparisons = []
    for (phase, path, peers, direction, size, repeats), group in groups.items():
        ranks = [int(p) for p in peers.split("+")]
        target = "single" if path == "mesh" else "multi"
        endpoints = {
            tuple(routes[str(r["run"])].get(rank) for rank in ranks)
            for r in group.values()
        }
        if len(endpoints) != 1 or None in next(iter(endpoints)):
            issues.append(
                f"{phase} {path} {peers}: endpoint mismatch, excluded from paths.csv"
            )
            continue
        row: Row = dict(
            phase=phase,
            path=path,
            peers=peers,
            direction=direction,
            bytes_per_peer=size,
            repeats=repeats,
            min_overlap_pct=min(r["min_overlap_pct"] for r in group.values()),
        )
        active = {}
        for label in ("default", "single", "multi", "urma"):
            result = group.get(label)
            prefix = "urma" if label == "urma" else "mte_" + label
            row[prefix + "_GB_s"] = result["payload_GB_s"] if result else ""
            row[prefix + "_us"] = result["mean_us"] if result else ""
            evidence = (
                active_ports(result, samples[result["run"], result["case"]])
                if result
                else {}
            )
            active[label] = evidence
            row[prefix + "_a0_ports"] = " ".join(map(str, evidence.get(0, [])))
        row["multi_vs_default_bw_pct"] = ""
        if "multi" in group and "default" in group:
            row["multi_vs_default_bw_pct"] = round(
                100
                * (
                    float(group["default"]["mean_us"])
                    / float(group["multi"]["mean_us"])
                    - 1
                ),
                2,
            )
        row["compared_mte"] = target
        status = "missing_run"
        if target in group and "urma" in group:
            status = "unverified"
            ids = active[target]
            if all(set(active[x]) == {0, *ranks} for x in (target, "urma")):
                if ids != active["urma"]:
                    status = "different_ports"
                elif any(
                    len(v)
                    != (
                        len(ranks)
                        if path == "mesh" and rank == 0
                        else PORT_COUNTS[path]
                    )
                    for rank, v in ids.items()
                ):
                    status = "unexpected_count"
                else:
                    status = "same_active_ports"
            if status in ("different_ports", "unexpected_count"):
                issues.append(f"{phase} {path} {peers} {direction}: {status}")
        row["port_check"] = status
        comparisons.append(row)
    return comparisons
