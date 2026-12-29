"""Aggregate paired, single-slot CANN / DG async samples, standard library only."""

import argparse
import json
import math
import statistics
import zipfile
from pathlib import Path

from sweep_report import (
    ATTN,
    EXPERTS,
    TOPK,
    aggregate,
    check,
    collect,
    load,
    save,
    spread,
)

NAMES = ("cann", "dg")
LIMIT = 5


def read(path):
    runs = {}
    with zipfile.ZipFile(path) as z:
        head = z.read("cann-head.txt").decode().strip()
        hashes = z.read("cann.sha256")
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            rec = json.loads(z.read(name))
            cp, rank = rec["cp"], rec["rank"]
            group = runs.setdefault(cp, {})
            check(
                name == f"cp{cp}-{rank}.json" and rank not in group and cp in (1, 2, 4),
                "rank",
            )
            group[rank] = rec
    for ranks in runs.values():
        check(set(ranks) == set(range(2 * ATTN)), "expected 4A4F")
        check(
            all(
                r["series"].keys() == ranks[0]["series"].keys() for r in ranks.values()
            ),
            "different T",
        )
    check(runs, "no runs")
    return runs, head, hashes


def prepare(ranks, cp, n, previous):
    group = [ranks[i]["series"][str(n)] for i in range(2 * ATTN)]
    order = [list(r) for r in group[0]["rounds"]]
    width = ATTN // cp
    checks = []
    for rank, d in enumerate(group):
        check(
            order == [list(r) for r in d["rounds"]]
            and all(set(r) == set(NAMES) for r in d["rounds"]),
            "timing order",
        )
        if previous:
            base = previous[f"cp{cp}"][rank]
            check(base["weights"] == ranks[rank]["weights"], "different DG weights")
            if rank < ATTN:
                check(
                    d["source"] == base["series"][str(n)]["inputs"][0],
                    "different source",
                )
        if rank < ATTN:
            for snapshot in ("parity", "parity_final"):
                item = d[snapshot]
                check(
                    all(math.isfinite(float(v)) for v in item.values()),
                    "nonfinite parity",
                )
                checks.append(
                    dict(
                        cp=cp,
                        rows=n,
                        rank=rank,
                        point=snapshot,
                        **item_without_rows(item),
                        repeat_cann=d["repeat_cann"]["rel_l2"],
                        repeat_dg=d["repeat_dg"]["rel_l2"],
                    )
                )
        else:
            # There is one publication per rank for each timed or warmup sample.
            actual = 2 + sum(
                len(r["cann"]) + ranks[rank]["warmup"] for r in d["rounds"]
            )
            local = EXPERTS // ATTN
            check(
                d["counts"]
                == [actual * width, n * TOPK // (width * local), actual * n * TOPK],
                "CANN counts",
            )
            for field in ("receipts", "final_receipts"):
                check(
                    [t[1:] for t in d[field]]
                    == [[2 * i, 0, n * cp, n * TOPK // width] for i in range(width)],
                    "DG claims",
                )
    return group, checks, order


def item_without_rows(item):
    return dict(
        output_rows=item["rows"],
        cos=item["cos"],
        rel_l2=item["rel_l2"],
        max_abs=item["max_abs"],
    )


def one(ranks, cp, n, previous):
    group, checks, order = prepare(ranks, cp, n, previous)
    mode = f"cp{cp}"
    series = {}
    pairs = {}
    for k in NAMES:
        series[k] = [dict(rounds=[r[k] for r in d["rounds"]]) for d in group]
        pairs[k] = collect(series[k], mode, n, slots=1)
    for a, b in zip(*pairs.values(), strict=True):
        check(
            (a["round"], a["pair"], a["ticks"]) == (b["round"], b["pair"], b["ticks"]),
            "unpaired",
        )
        late = a["late"] + b["late"]
        for x in (a, b):
            x["own_late"] = x["late"]
            x["late"] = late
    summary = {}
    rounds = {}
    detailed = []
    for k in NAMES:
        s, rs = aggregate(series[k], mode, n, pairs[k])
        s["backend"] = k
        s["ffn_only_ns"] = s["ffn_ns"]
        s["ex_send_ns"] = s["ffn_ns"] + s["recv_ns"]
        s["ffn_call_ms"] = s["ffn_ms"] / s["ffns_per_F"]
        s["a_total_ms"] = s["send_ms"] + s["recv_ms"]
        summary[k] = s
        rounds[k] = rs
        for p in pairs[k]:
            detailed.append(dict(backend=k, first=order[p["round"] - 1][0], **p))
    a, b = summary.values()
    comp = dict(
        cp=cp,
        dp=ATTN // cp,
        rows=n,
        global_tokens=ATTN * n,
        global_routes=ATTN * n * TOPK,
        ffns_per_F=ATTN // cp,
        samples=a["pairs"],
        excluded=a["excluded"],
        stable=a["stable"] and b["stable"],
    )
    deltas = [
        d["card_ns_route"] / c["card_ns_route"]
        for c, d in zip(*rounds.values(), strict=True)
    ]
    for col in (
        "card_ns_route",
        "send_ns",
        "ffn_ns",
        "recv_ns",
        "ex_send_ns",
        "send_ms",
        "ffn_ms",
        "recv_ms",
        "ffn_call_ms",
        "a_total_ms",
    ):
        comp[f"cann_{col}"] = a[col]
        comp[f"dg_{col}"] = b[col]
        comp[f"dg_over_cann_{col}"] = b[col] / a[col]
    ratio = b["card_ns_route"] / a["card_ns_route"]
    check(0.1 < ratio < 10, "check order of magnitude")
    comp.update(
        dg_saving_pct=100 * (1 - ratio),
        dg_efficiency_ratio=1 / ratio,
        dg_wins=sum(r < 1 for r in deltas),
        rounds=len(deltas),
        ratio_spread_pct=spread(deltas),
        cosine_min=min(y["cos"] for y in checks),
        rel_l2_max=max(y["rel_l2"] for y in checks),
    )
    comp["stable"] = comp["stable"] and comp["ratio_spread_pct"] <= LIMIT
    return comp, list(summary.values()), checks, detailed


def report(path, out, prior):
    runs, head, _ = read(path)
    variants = {
        (
            r.get("source_order", "contiguous"),
            r.get("dispatch_rows_per_step", 2),
            r.get("combine_rows_per_step", 2),
            r.get("combine_inflight_groups", 1),
            r.get("dispatch_mesh_aivs", None),
            r.get("combine_p1_aivs", 0),
            r.get("dispatch_p1_aivs", 0),
            r.get("combine_mesh_aivs", 0),
            r.get("dispatch_dedup", False),
            r.get("send_bucket", False),
            r.get("early_reduce", False),
            r.get("combine_compress", False),
            r.get("dispatch_transport", "mte"),
            r.get("combine_transport", "mte"),
        )
        for ranks in runs.values()
        for r in ranks.values()
    }
    check(
        len(variants) == 1,
        "mixed DG kernel or transport settings",
    )
    (
        source_order,
        dispatch_rows,
        combine_rows,
        combine_groups,
        dispatch_mesh_aivs,
        combine_p1_aivs,
        dispatch_p1_aivs,
        combine_mesh_aivs,
        dedup,
        bucket,
        early_reduce,
        combine_compress,
        dispatch_transport,
        combine_transport,
    ) = variants.pop()
    previous = load(prior) if prior else None
    out.mkdir(exist_ok=True, parents=True)
    comparisons = []
    summary = []
    checks = []
    observations = []
    print("CANN", head, "prior weights and inputs checked", bool(previous))
    for cp, group in sorted(runs.items(), reverse=True):
        for n in sorted(map(int, group[0]["series"])):
            comp, values, accuracy, per_call = one(group, cp, n, previous)
            comparisons.append(comp)
            summary.extend(values)
            checks.extend(accuracy)
            observations.extend(per_call)
            print(
                cp,
                n,
                *[
                    round(comp[c], 3)
                    for c in (
                        "cann_card_ns_route",
                        "dg_card_ns_route",
                        "dg_saving_pct",
                        "dg_over_cann_ffn_ns",
                    )
                ],
                comp["dg_wins"],
                "ok" if comp["stable"] else "check",
            )
    for name, items in [
        ("comparisons", comparisons),
        ("summary", summary),
        ("parity", checks),
        ("samples", observations),
    ]:
        for item in items:
            item["dg_source_order"] = source_order
            item["dg_dispatch_rows_per_step"] = dispatch_rows
            item["dg_combine_rows_per_step"] = combine_rows
            item["dg_combine_inflight_groups"] = combine_groups
            item["dg_dispatch_mesh_aivs"] = dispatch_mesh_aivs
            item["dg_combine_p1_aivs"] = combine_p1_aivs
            item["dg_dispatch_p1_aivs"] = dispatch_p1_aivs
            item["dg_combine_mesh_aivs"] = combine_mesh_aivs
            item["dg_dispatch_dedup"] = dedup
            item["dg_send_bucket"] = bucket
            item["dg_early_reduce"] = early_reduce
            item["dg_combine_compress"] = combine_compress
            item["dg_dispatch_transport"] = dispatch_transport
            item["dg_combine_transport"] = combine_transport
        save(out / f"{name}.csv", items)
    print(
        "raw",
        len(observations),
        "late",
        sum(bool(i["own_late"]) for i in observations),
        "output cos min",
        min(v["cos"] for v in checks),
        "rel l2 mean,max",
        statistics.mean(v["rel_l2"] for v in checks),
        max(v["rel_l2"] for v in checks),
    )
    print("repeat max rel L2", *[max(v["repeat_" + k] for v in checks) for k in NAMES])
    print(
        "min guard us",
        *[min(v[k] for v in observations) for k in ("ffn_guard_us", "recv_guard_us")],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    report(args.archive, args.out, args.previous)
