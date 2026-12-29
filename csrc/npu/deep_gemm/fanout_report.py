"""Compare concurrent FFN consumers of one fixed A0 input."""

import argparse
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ffn_profile import PipelineReport, decode
from sweep_report import ATTN, NS_PER_MS, TOPK, check, compression_stats

INPUT_BYTES = 5120 + 160  # FP8 + packed MX scales per routed row
MIN_OVERLAP = 0.8


def accepted(wave):
    # FFN cannot start before submission begins + device sleep, and must
    # finish by the host sync return. Bound overlap without shared NPU clocks.
    lower, upper = [], []
    for s in wave:
        start = s["before"] + s["sleep_ms"] * NS_PER_MS
        duration = s["ms"] * NS_PER_MS
        check(
            s["before"] <= s["submitted"] <= s["done"] and duration > 0,
            "invalid FFN timestamps",
        )
        if s["submitted"] >= start:
            return False
        lower.append(start + duration)
        upper.append(s["done"] - duration)
    return len(wave) == 1 or min(lower) - max(upper) >= (
        MIN_OVERLAP * min(s["ms"] for s in wave) * NS_PER_MS
    )


def summarize(group, rows, settings, pipeline):
    routes = rows * TOPK // ATTN
    samples = defaultdict(list)
    rejected = defaultdict(int)
    for batch in zip(*(r["samples"] for r in group), strict=True):
        n = batch[0]["active_f"]
        gen = batch[0]["generation"]
        check(
            n in (1, 2, 4)
            and all(
                (s["active_f"], s["generation"], s["round"])
                == (n, gen, batch[0]["round"])
                for s in batch
            ),
            "mismatched test case",
        )
        owners = batch[ATTN:]
        for owner, s in enumerate(owners):
            check(s["receipt"] == [gen, 0, 0, rows, routes], "wrong FFN receipt")
            if settings["ffn_profile"]:
                p = s["profile"]
                fields = decode(p)
                if settings["dispatch_dedup"] and settings["ffn_profile"] == 2:
                    expected = group[0]["expected_dedup"][owner]
                    check(
                        all(fields.get(k) == v for k, v in expected.items()),
                        f"F{owner} counters disagree with A0, expected {expected}",
                    )
                check(
                    p[25:29] == [1, rows, 0, 1] and fields["blocks"] > 0,
                    "expected a single source A0",
                )
        waves = [[s for s in owners if s["wave"] == i] for i in range(ATTN // n)]
        check(all(len(w) == n for w in waves), "wrong active F count")
        if not all(accepted(w) for w in waves):
            rejected[n] += 1
            continue
        samples[n].append((owners, waves))
    for n in sorted(samples.keys() | rejected.keys()):
        batches = samples[n]
        check(batches, f"A0 rows={rows} active_f={n}: no aligned samples")
        owners = [s for group, _ in batches for s in group]
        wave_ms = mean(
            max(s["ms"] for s in wave) for _, waves in batches for wave in waves
        )
        row = dict(
            **settings,
            rows=rows,
            active_f=n,
            routes_per_f=routes,
            valid=len(batches),
            rejected=rejected[n],
            mean_f_ms=mean(s["ms"] for s in owners),
            mean_wave_ms=wave_ms,
            routes_per_s=n * routes * 1e3 / wave_ms,
            input_equiv_GB_s=n * routes * INPUT_BYTES / (wave_ms * 1e6),
        )
        if settings["ffn_profile"]:
            profiles = [decode(s["profile"]) for s in owners]

            def total(key, records=profiles):
                return sum(p[key] for p in records)

            row.update(
                dispatch_wait_pct=100 * total("dispatch_wait") / total("aic"),
                pull_span_per_block=(total("pull_end") - total("pull_begin"))
                / total("blocks"),
                pull_issue_per_block=total("pull_issue") / total("blocks"),
                push_issue_per_block=total("push_issue") / total("blocks"),
                mean_peak_write_groups=total("peak_write_groups") / len(profiles),
                write_window_full_per_block=total("write_window_full")
                / total("blocks"),
                write_cq_misses_per_block=total("cq_misses") / total("blocks"),
                read_cq_misses_per_block=total("read_cq_misses") / total("blocks"),
            )
            if settings["dispatch_dedup"] and settings["ffn_profile"] == 2:
                saved = total("saved_reads")
                row["mean_remote_rows_per_f"] = routes - saved / len(profiles)
                row["saved_read_pct"] = 100 * saved / (routes * len(profiles))
            for group, _ in batches:
                for owner, s in enumerate(group):
                    pipeline.add(
                        s["profile"],
                        **settings,
                        rows_per_A=rows,
                        active_f=n,
                        f_rank=owner,
                    )
        yield {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def report(path, out):
    with zipfile.ZipFile(path) as z:
        ranks = [json.loads(z.read(f"fanout-{i}.json")) for i in range(2 * ATTN)]
    for rank in ranks:
        # Archives before the row controls always used two rows per turn.
        rank.setdefault("dispatch_rows_per_step", 2)
        rank.setdefault("combine_rows_per_step", 2)
        rank.setdefault("combine_inflight_groups", 1)
        rank.setdefault("dispatch_mesh_aivs", None)
        rank.setdefault("combine_p1_aivs", 0)
        rank.setdefault("dispatch_p1_aivs", 0)
        rank.setdefault("combine_mesh_aivs", 0)
        rank.setdefault("dispatch_dedup", False)
        rank.setdefault("send_bucket", False)
        rank.setdefault("early_reduce", False)
        rank.setdefault("combine_compress", False)
    keys = (
        "dispatch_rows_per_step",
        "combine_rows_per_step",
        "combine_inflight_groups",
        "dispatch_mesh_aivs",
        "combine_p1_aivs",
        "dispatch_p1_aivs",
        "combine_mesh_aivs",
        "dispatch_dedup",
        "send_bucket",
        "early_reduce",
        "combine_compress",
        "dispatch_transport",
        "combine_transport",
        "source_order",
        "ffn_profile",
    )
    settings = {k: ranks[0][k] for k in keys}
    for i, r in enumerate(ranks):
        check(
            r["mode"] == "fanout"
            and r["rank"] == i
            and r["series"].keys() == ranks[0]["series"].keys()
            and all(r[k] == v for k, v in settings.items()),
            "mixed fanout runs",
        )
    pipeline = PipelineReport()
    records = []
    for n in ranks[0]["series"]:
        group = [r["series"][n] for r in ranks]
        for row in summarize(group, int(n), settings, pipeline):
            if settings["combine_compress"]:
                row.update(compression_stats(group[0]["packed_rows"], int(n) * TOPK))
            records.append(row)
            print("FANOUT", json.dumps(row))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "fanout.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if settings["ffn_profile"]:
        pipeline.save(out / "ffn_pipeline.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.path, args.out)
