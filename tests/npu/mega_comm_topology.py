# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Audit eight-card DG endpoint selection and map EIDs to configured UB ports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from tests.npu import dg_comm

WORLD = 8
CORES = 32


def eid_label(value: str) -> str:
    raw = value.lower().removeprefix("0x").replace(":", "").replace("-", "")
    if not re.fullmatch(r"[0-9a-f]{32}", raw):
        return ""
    return hashlib.sha256(bytes.fromhex(raw)).hexdigest()[:12]


def ports(value: list[str] | str) -> list[str]:
    items = value.split(",") if isinstance(value, str) else value
    return sorted({str(p).strip() for p in items if p and p != "d2h"})


def load(path: Path, issues: Counter) -> dict:
    try:
        raw = path.read_bytes()
        doc = json.loads(raw)
        if isinstance(doc, dict):
            return doc
    except (OSError, ValueError):
        pass
    issues[f"missing or invalid {path.name}"] += 1
    return {}


def inventory(root: dict, topo: dict, issues: Counter) -> tuple[list[dict], list[dict]]:
    edges = []
    for edge in topo.get("edge_list", []):
        for a, b in (("local_a", "local_b"), ("local_b", "local_a")):
            if a not in edge:
                continue
            local_ports = ports(edge.get(a + "_ports", []))
            if local_ports:
                edges.append(
                    dict(
                        local=str(edge[a]),
                        peer_local=str(edge.get(b, "")),
                        ports=" ".join(local_ports),
                        topology=edge.get("topo_type", ""),
                        link=edge.get("link_type", ""),
                        protocols=" ".join(edge.get("protocols", [])),
                    )
                )
    rows = []
    for card in root.get("rank_list", []):
        local = str(card.get("local_id", ""))
        for level in card.get("level_list", []):
            for addr in level.get("rank_addr_list", []):
                if addr.get("addr_type") != "EID" or addr.get("ports") == ["d2h"]:
                    continue
                label = eid_label(addr.get("addr", ""))
                group = ports(addr.get("ports", []))
                if not label or not group:
                    issues["unusable EID or empty port group"] += 1
                    continue
                matching = [
                    e
                    for e in edges
                    if e["local"] == local
                    and set(group).intersection(e["ports"].split())
                ]
                mapped = {p for e in matching for p in e["ports"].split()}
                if edges and not set(group) <= mapped:
                    issues["rootinfo ports missing from topology"] += 1
                direct = {
                    e["peer_local"]
                    for e in matching
                    if e["peer_local"]
                    and e["link"] in ("", "PEER2PEER")
                    and e["topology"] in ("", "1DMESH", "MESH")
                }
                instance = str(level.get("net_instance_id", ""))
                rows.append(
                    dict(
                        physical=str(card.get("device_id", "")),
                        local=local,
                        layer=str(level.get("net_layer", "")),
                        network=level.get("net_type", ""),
                        instance=hashlib.sha256(instance.encode()).hexdigest()[:12]
                        if instance
                        else "",
                        plane=str(addr.get("plane_id", level.get("plane_id", ""))),
                        eid=label,
                        ports=" ".join(group),
                        count=len(group),
                        topology=" ".join(sorted({e["topology"] for e in matching})),
                        direct_local=" ".join(sorted(direct)),
                    )
                )
    if not rows:
        issues["no NPU port inventory"] += 1
    if not edges:
        issues["no topology edges"] += 1
    return rows, edges


def collect(
    folder: Path, mode: str, value: int, env: dict[str, str], issues: Counter
) -> dict[int, dict]:
    with (folder / f"{mode}.log").open("w") as log:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=8",
            "--module",
            "tests.npu.dg_comm.probe",
            str(folder / "dg"),
            mode,
            str(value),
        ]
        try:
            subprocess.run(
                cmd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=780,
            )
        except (OSError, subprocess.SubprocessError):
            issues[f"{mode} worker failure, see {mode}.log locally"] += 1
    return {r: load(folder / f"{mode}-{r}.json", issues) for r in range(WORLD)}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve(
    inventory: list[dict], physical: int | None, label: str, layer: int
) -> dict:
    choices = [
        row
        for row in inventory
        if label
        and row["eid"] == label
        and (physical is None or row["physical"] == str(physical))
    ]
    matches = [row for row in choices if row["layer"] == str(layer)]
    if matches:
        choices = matches
    return choices[0] if len(choices) == 1 else {}


def audit(
    folder: Path,
    cards: list[dict],
    dg: dict[int, dict],
    ccu: dict[int, dict],
    directions: list[str],
    issues: Counter,
) -> list[str]:
    queues, links, routes, lines = [], [], [], []
    for rank, info in dg.items():
        physical = info.get("physical")
        if physical is None:
            issues["physical ID unknown, matching only globally unique EIDs"] += 1
        available = {
            e["eid"]
            for e in info.get("endpoints", [])
            if e["protocol"] == "UBC_CTP" and e["eid"]
        }
        if info.get("endpoint_rc") != 0 or not available:
            issues["no HCOMM UBC_CTP endpoint inventory"] += 1
        for row in cards:
            if row["physical"] == str(physical):
                row.update(rank=rank, hcomm_ctp=row["eid"] in available)
        layers = {entry["index"]: entry for entry in info.get("layers", [])}
        selected = layers.get(1, {})
        layer = selected.get("layer", -1)
        if not selected or selected.get("rc") != 0:
            issues["DG layer topology unavailable"] += 1
        first: dict[tuple[int, int, str], dict] = {}
        for path in info.get("links", []):
            key = path["index"], path["peer"], path["protocol"]
            first.setdefault(key, path)
            net = layers[path["index"]]["layer"]
            src = resolve(cards, physical, path["src"], net)
            dst = resolve(cards, dg[path["peer"]].get("physical"), path["dst"], net)
            links.append(
                dict(
                    rank=rank,
                    **path,
                    layer=layers[path["index"]]["layer"],
                    topology=layers[path["index"]]["topology"],
                    first=first[key] is path,
                    src_ports=src.get("ports", ""),
                    dst_ports=dst.get("ports", ""),
                    src_plane=src.get("plane", ""),
                    dst_plane=dst.get("plane", ""),
                )
            )
        channels = info.get("urma", [])
        local = {q["src"] for q in channels}
        if len(channels) != CORES * len(directions) or len(local) != 1 or "" in local:
            issues["unexpected URMA channel count or local endpoint"] += 1
        if available and not local <= available:
            issues["selected URMA endpoint absent from HCOMM inventory"] += 1
        for index, q in enumerate(channels):
            if q["socket_port"] != dg[min(rank, q["peer"])].get("listen_port"):
                issues["unexpected bootstrap port"] += 1
            if q["peer"] == rank or not any(
                p["peer"] == q["peer"] and p["dst"] == q["dst"] for p in channels[:7]
            ):
                issues["channel destination differs from peer table"] += 1
            queues.append(
                dict(
                    rank=rank,
                    queue=index,
                    core=index % CORES,
                    direction=directions[index // CORES]
                    if index // CORES < len(directions)
                    else "unknown",
                    local_eid=q["src"],
                    bootstrap_peer=q["peer"],
                    bootstrap_eid=q["dst"],
                    socket_port=q["socket_port"],
                )
            )
        local_desc = resolve(cards, physical, next(iter(local), ""), layer)
        lines.append(
            f"rank {rank}  device {info.get('device')}  physical {physical}  "
            f"layers[1]={layer} {selected.get('topology', '?')}  "
            f"CTP {len(available)} available  "
            f"{len(channels)} queues -> {','.join(sorted(local)) or '?'}  "
            f"plane {local_desc.get('plane') or '?'}  "
            f"ports [{local_desc.get('ports', '?')}]"
        )
        for engine, rows in (
            ("mte", info.get("mte", [])),
            ("urma", channels[:7]),
            ("ccu", ccu.get(rank, {}).get("ccu", [])),
        ):
            if engine == "ccu" and not ccu:
                continue
            expected = (
                [rank ^ x for x in range(4, 8)]
                if engine == "ccu"
                else [r for r in range(WORLD) if r != rank]
            )
            if [q["peer"] for q in rows] != expected:
                issues[f"{engine} missing or unordered peer table"] += 1
            for q in rows:
                peer = q["peer"]
                net = q.get("layer", layer)
                protocol = "UB_MEM" if engine == "mte" else "UBC_CTP"
                candidate = first.get((1, peer, protocol), {})
                if engine != "ccu" and (candidate.get("src"), candidate.get("dst")) != (
                    q["src"],
                    q["dst"],
                ):
                    issues[f"{engine} differs from first matching graph link"] += 1
                if engine == "urma":
                    reverse = dg[peer].get("urma", [])
                    if not reverse or reverse[0]["src"] != q["dst"]:
                        issues["target EID differs from remote DG endpoint"] += 1
                src = resolve(cards, physical, q["src"], net)
                dst = resolve(cards, dg[peer].get("physical"), q["dst"], net)
                if not src or not dst:
                    issues[f"{engine} endpoint mapping incomplete"] += 1
                routes.append(
                    dict(
                        engine=engine,
                        rank=rank,
                        peer=peer,
                        index=q.get("index", 1),
                        layer=net,
                        order=q.get("order", candidate.get("order", "")),
                        src=q["src"],
                        dst=q["dst"],
                        src_network=src.get("network", ""),
                        dst_network=dst.get("network", ""),
                        src_plane=src.get("plane", ""),
                        dst_plane=dst.get("plane", ""),
                        src_ports=src.get("ports", ""),
                        dst_ports=dst.get("ports", ""),
                    )
                )
    write_csv(folder / "queues.csv", queues)
    write_csv(folder / "links.csv", links)
    write_csv(folder / "routes.csv", routes)
    for engine in ("mte", "urma", "ccu"):
        targets = [
            r
            for r in routes
            if r["engine"] == engine and r["rank"] >= 4 and r["peer"] == 0
        ]
        if targets:
            lines.append(
                f"{engine} F4-7 -> A0 target EID and configured ports: "
                + "  ".join(
                    f"F{r['rank']} {r['dst'] or '?'} [{r['dst_ports'] or '?'}]"
                    for r in targets
                )
            )
    for rank in range(4, WORLD):
        options = [
            r
            for r in links
            if r["rank"] == rank and r["peer"] == 0 and r["protocol"] == "UBC_CTP"
        ]
        if options:
            groups = [
                f"L{r['layer']} {r['topology']} "
                f"[{r['src_ports'] or '?'}] -> [{r['dst_ports'] or '?'}]"
                for r in options
            ]
            lines.append(f"F{rank} -> A0 CTP candidates: " + " | ".join(groups))
    return lines


def traffic(path: Path, folder: Path, issues: Counter) -> list[str]:
    # msprof port IDs and topology port names can use different namespaces.
    # Report the observed distribution independently of endpoint membership.
    groups: dict[tuple[str, int, str, str, str], dict[int, float]] = defaultdict(dict)
    try:
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                if int(r["rank"]) != 0:
                    continue
                side = {"dispatch": "tx", "combine": "rx"}[r["direction"]]
                key = (r["run"], int(r["case"]), r["requested"], r["peers"], side)
                val = float(r[side + "_GB_s"])
                port = int(r["port"])
                if not math.isfinite(val) or val < 0 or port in groups[key]:
                    raise ValueError("invalid port sample")
                groups[key][port] = val
        if not groups:
            raise ValueError("missing A0 counters")
    except (OSError, csv.Error, KeyError, TypeError, ValueError):
        issues["missing or invalid A0 ports.csv"] += 1
        return []
    rows, lines = [], []
    for (run, case, engine, peers, side), values in groups.items():
        total = sum(values.values())
        if total <= 0:
            issues["no A0 traffic in sampled direction"] += 1
            continue
        detail = " ".join(f"{p}={v:g}" for p, v in sorted(values.items()))
        share = round(100 * max(values.values()) / total, 2)
        rows.append(
            dict(
                run=run,
                case=case,
                engine=engine,
                peers=peers,
                side=side,
                total_GB_s=round(total, 4),
                busiest_pct=share,
                port_GB_s=detail,
            )
        )
        if peers in ("4", "4+5", "4+5+6", "4+5+6+7"):
            lines.append(
                f"{engine} F{peers} A0 {side} {total:.2f} GB/s  "
                f"busiest {share}%  msprof port=GB/s {detail}"
            )
    write_csv(folder / "a0_traffic.csv", rows)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rootinfo", type=Path, default=Path("/etc/hccl_rootinfo.json")
    )
    parser.add_argument(
        "--topo", type=Path, help="Override topo_file_path from rootinfo"
    )
    parser.add_argument("--output", type=Path, help="Fresh output directory")
    parser.add_argument(
        "--ports-csv",
        type=Path,
        help="Read sampled A0 traffic from mega_comm_bandwidth ports.csv",
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="Read JSON only, without importing torch or accessing devices",
    )
    parser.add_argument(
        "--urma",
        choices=("combine", "dispatch", "both"),
        default="combine",
        help="Model 32 channels for one direction or 64 for both",
    )
    parser.add_argument(
        "--skip-ccu", action="store_true", help="Probe only MTE and URMA"
    )
    parser.add_argument("--ccu-layer-index", type=int, default=1)
    args = parser.parse_args()
    if args.ccu_layer_index < 0:
        parser.error("negative CCU layer index")
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
    else:
        Path("build").mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="topology.", dir="build")).resolve()
    print(f"RUN_DIR={folder}", flush=True)
    issues: Counter[str] = Counter()
    root = load(args.rootinfo, issues)
    topo = args.topo
    if not topo and root.get("topo_file_path"):
        topo = args.rootinfo.parent / root["topo_file_path"]
    cards, edges = inventory(root, load(topo, issues) if topo else {}, issues)
    for row in cards:
        row.update(rank="", hcomm_ctp="")
    lines = ["Configured endpoint groups. Physical port traffic requires UB counters."]
    meta = dict(static_only=args.static_only)
    if args.static_only:
        lines.append("Static mode. No runtime selection observed.")
    else:
        directions = ["combine", "dispatch"] if args.urma == "both" else [args.urma]
        env = dict(
            os.environ,
            TASK_QUEUE_ENABLE="0",
            HCCL_NPU_SOCKET_PORT_RANGE="auto",
            AFD_DG_FFN_PROFILE="0",
        )
        env.setdefault("HCCL_BUFFSIZE", "1600")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.pop("HCCL_OP_EXPANSION_MODE", None)
        env.pop("ASCEND_LAUNCH_BLOCKING", None)
        keys = (
            "ASCEND_RT_VISIBLE_DEVICES",
            "ASCEND_VISIBLE_DEVICES",
            "HCCL_BUFFSIZE",
            "HCCL_NPU_SOCKET_PORT_RANGE",
            "HCCL_OP_EXPANSION_MODE",
            "TASK_QUEUE_ENABLE",
            "HCCL_INTRA_ROCE_ENABLE",
            "HCCL_INTRA_PCIE_ENABLE",
            "HCCL_RDMA_QPS_PER_CONNECTION",
        )
        meta.update(
            urma=args.urma,
            ccu_layer_index=None if args.skip_ccu else args.ccu_layer_index,
            environment={key: env.get(key) for key in keys},
        )
        try:
            print("Building the host probe", flush=True)
            build = dg_comm.build(
                folder, [] if args.skip_ccu else ["ccu"], [], topology=True
            )
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            print(exc, file=sys.stderr)
            issues["DG probe build failed"] += 1
        else:
            print("Reading HCCL graph and opening DG channels", flush=True)
            dg = collect(folder, "dg", CORES * len(directions), env, issues)
            ccu = {}
            if not args.skip_ccu:
                if (build / "ccu.so").exists():
                    print("Opening CCU channels in their own domain", flush=True)
                    ccu = collect(folder, "ccu", args.ccu_layer_index, env, issues)
                else:
                    issues["CCU probe build failed"] += 1
            lines.extend(audit(folder, cards, dg, ccu, directions, issues))
    write_csv(folder / "inventory.csv", cards)
    write_csv(folder / "edges.csv", edges)
    for device in sorted({c["physical"] for c in cards}):
        groups = [
            f"{c['network']} plane={c['plane'] or '?'} {c['eid']} [{c['ports']}]"
            for c in cards
            if c["physical"] == device
        ]
        lines.append(f"physical {device} configured: " + "  ".join(groups))
    if args.ports_csv:
        lines.extend(traffic(args.ports_csv, folder, issues))
    lines.append("INCOMPLETE" if issues else "OK")
    lines.extend(f"{key} ({count})" for key, count in issues.items())
    (folder / "meta.json").write_text(json.dumps(dict(meta, issues=issues), indent=2))
    summary = "\n".join(lines)
    (folder / "summary.txt").write_text(summary + "\n")
    archive = folder / "report.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.iterdir()):
            if path.suffix in (".csv", ".json", ".txt"):
                z.write(path, path.name)
    print(summary)
    print(f"REPORT={archive}")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
