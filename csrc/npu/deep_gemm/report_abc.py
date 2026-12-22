"""Verify the native A reference and tabulate matched reduction ablations."""

import argparse
import json
import statistics
import zipfile
from collections import Counter
from pathlib import Path

from sweep_report import (
    EXPERTS,
    MAX_SPREAD_PCT,
    TOPK,
    aggregate,
    check,
    collect,
    load,
    save,
)

MODES = "ABC"
CONTRASTS = ("AB", "BC", "AC")


def read_archive(path):
    data = {}
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("abc.json"))
        for name in z.namelist():
            if not name.startswith("ep") or not name.endswith(".json"):
                continue
            r = json.loads(z.read(name))
            ep, rank = r["world"], r["rank"]
            check(name == f"ep{ep}-{rank}.json" and ep in (4, 8), "unexpected report")
            group = data.setdefault(ep, {})
            check(rank not in group, "duplicate rank")
            group[rank] = r
    check(data, "no reports")
    for world, ranks in data.items():
        check(set(ranks) == set(range(world)), "missing ranks")
        check(len({manifest[f"{world}{v}"]["sha256"] for v in MODES}) == 3, "ELF")
        expected = {manifest[f"{world}{v}"]["kernel"] for v in MODES}
        for r in ranks.values():
            check(r["series"].keys() == ranks[0]["series"].keys(), "row coverage")
            check(set(r["jit"]) == expected, "JIT manifest")
    return data


def verify(ranks, n, reference):
    world = len(ranks)
    mode = f"ep{world}"
    group = [ranks[i]["series"][str(n)] for i in range(world)]
    orders = ["".join(r) for r in group[0]["rounds"]]
    position_counts = [Counter(col) for col in zip(*orders, strict=True)]
    check(
        all(
            c == Counter({v: len(orders) // 3 for v in MODES}) for c in position_counts
        ),
        "run order",
    )
    for i, d in enumerate(group):
        check(orders == ["".join(r) for r in d["rounds"]], "variant order mismatch")
        slots = {"0", "1"} if world == 4 else {str(i // 4)}
        check(d["inputs"].keys() == d["outputs"].keys() == slots, "slot coverage")
        if reference:
            base = reference[mode][i]
            old = base["series"][str(n)]
            check(base["weights"] == ranks[i]["weights"], "prior weights")
            check(
                d["inputs"] == old["inputs"] and d["outputs"] == old["outputs"],
                f"{world}/{n}/{i} prior snapshots",
            )
        for v in MODES:
            expected = [n * world * TOPK // EXPERTS] * (EXPERTS // world)
            check(d["counters"][v] == {s: expected for s in slots}, "per-expert routes")
    return group, orders


def pct(new, old):
    return (new / old - 1) * 100


def report(path, out, previous=None):
    data = read_archive(path)
    reference = load(previous) if previous else None
    measures = []
    comparisons = []
    rounds = []
    samples = []
    for world, ranks in sorted(data.items()):
        name = f"ep{world}"
        for n in sorted(map(int, ranks[0]["series"])):
            group, orders = verify(ranks, n, reference)
            series = {}
            pairs = {}
            for v in MODES:
                rows = [
                    dict(
                        rounds=[r[v]["pairs"] for r in d["rounds"]],
                        control=[r[v]["control"] for r in d["rounds"]],
                    )
                    for d in group
                ]
                series[v] = rows
                pairs[v] = collect(rows, name, n)
            # Discard a late pair for all three variants.
            for triplet in zip(*pairs.values(), strict=True):
                check(
                    len({(d["round"], d["pair"], d["ticks"]) for d in triplet}) == 1,
                    "unmatched delay",
                )
                late = sum(d["late"] for d in triplet)
                for d in triplet:
                    d["local_late"] = d["late"]
                    d["late"] = late
            stats = {}
            per_round = {}
            for v in MODES:
                values, metrics = aggregate(series[v], name, n, pairs[v])
                values["variant"] = v
                values["continuous_ms"] = values["continuous_ns"] * TOPK * n / 1e6
                values["stable_control"] = (
                    values["continuous_spread_pct"] <= MAX_SPREAD_PCT
                )
                stats[v] = values
                per_round[v] = metrics
                measures.append(values)
                for records, store in [(metrics, rounds), (pairs[v], samples)]:
                    for item in records:
                        store.append(
                            dict(variant=v, order=orders[item["round"] - 1], **item)
                        )
            row = dict(
                ep=world,
                rows=n,
                rounds=len(orders),
                paired_excluded=stats["A"]["excluded"],
            )
            for field, label in [
                ("card_ns_route", "delayed"),
                ("continuous_ns", "continuous"),
            ]:
                row[label + "_stable"] = all(
                    stats[v]["stable" if label == "delayed" else "stable_control"]
                    for v in MODES
                )
                for v in MODES:
                    row[f"{label}_{v}_ns"] = stats[v][field]
                    row[f"{label}_{v}_ms"] = stats[v][field] * n * TOPK / 1e6
                for x, y in CONTRASTS:
                    key = f"{label}_{y}_vs_{x}"
                    changes = [
                        pct(b[field], a[field])
                        for a, b in zip(per_round[x], per_round[y], strict=True)
                    ]
                    row[key + "_pct"] = pct(stats[y][field], stats[x][field])
                    row[key + "_wins"] = sum(z < 0 for z in changes)
                    row[key + "_median_pct"] = statistics.median(changes)
                    row[key + "_min_pct"] = min(changes)
                    row[key + "_max_pct"] = max(changes)
            print(
                world,
                n,
                *(f"{row[f'delayed_{v}_ns']:.2f}" for v in MODES),
                *(f"{row[f'delayed_{y}_vs_{x}_pct']:+.2f}%" for x, y in CONTRASTS),
                "ok" if row["delayed_stable"] else "check",
            )
            comparisons.append(row)
    out.mkdir(parents=True, exist_ok=True)
    for key, records in [
        ("summary", measures),
        ("contrasts", comparisons),
        ("rounds", rounds),
        ("pairs", samples),
    ]:
        save(out / f"{key}.csv", records)
    print(
        "cells",
        len(measures),
        "pairs",
        len(samples),
        "late",
        sum(bool(d["local_late"]) for d in samples),
        "prior",
        bool(previous),
    )
    for timing in ("stable", "stable_control"):
        print(
            "review",
            timing,
            [(r["mode"], r["rows"], r["variant"]) for r in measures if not r[timing]],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    report(args.archive, args.out, args.previous)
