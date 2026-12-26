"""Decode DG pipeline records after the run, without an NPU or torch."""

import csv
import gzip
from array import array
from collections import defaultdict
from math import ceil

# Offsets in async_mega_ffn.hpp. Timestamps on AIV1 are relative to its loop.
FIELDS = (  # noqa: SIM905 - mirror the four 64-byte regions in device order.
    "step claim_wait setup aic dispatch_wait linear1_wait ring_wait join "
    "blocks pull_begin pull_end push_begin push_end aiv drain "
    "pending_start pending_half pending_end pull_issue push_issue "
    "pull_ring_misses output_misses cq_misses polls "
    "weights source_mask rows layer width read_cq_misses "
    "peak_write_groups write_window_full"
).split()
TIMES = (  # noqa: SIM905 - keep related elapsed times together.
    "claim_wait setup aic dispatch_wait linear1_wait ring_wait join "
    "pull_begin pull_end push_begin push_end aiv drain pull_issue push_issue "
    "weights overlap_window push_tail"
).split()


# Keep in device order (FfnDetail::Metric and FfnDetail::snapshot).
DETAIL_FIELDS = (  # noqa: SIM905
    "pull_route pull_reuse pull_load pull_full pull_store pull_read pull_metadata "
    "pull_flush pull_credit pull_commit pull_barrier pull_poll pull_publish "
    "push_route push_load push_store push_write push_flush push_credit push_commit "
    "push_barrier push_poll push_publish activation linear2 dispatch_progress "
    "idle idle_turns drain_only drain_turns pull_check pull_prefix push_check "
    "push_load_lock push_store_lock activation_input linear2_fix full_idle"
).split()
PREFIX = (  # noqa: SIM905
    "activation linear2 dispatch_progress push_issue idle idle_turns "
    "cq_misses push_poll write_window_full drain_only "
    "activation_input linear2_fix full_idle"
).split()
COUNTS = {"idle_turns", "drain_turns", "cq_misses", "write_window_full"}
HEADER = len(FIELDS) + len(DETAIL_FIELDS) + 2
STRIDE = 6 + 2 * len(PREFIX)
BLOCKS_PER_GROUP = 16
DEDUP_TRAILER = ("dedup_prefill", "cached_tokens", "saved_reads")
ACTIVITIES = PREFIX[:5]  # Disjoint portions of the sampled AIV1 loop.
SUBSETS = ("drain_only", "full_idle", "activation_input", "linear2_fix")


def valid_subsets(d):
    return (
        d["drain_only"] + d["full_idle"] <= d["idle"]
        and d["activation_input"] <= d["activation"]
        and d["linear2_fix"] <= d["linear2"]
    )


def read_device_records(tensor, claims=None):
    """Copy only after timing. Never serialize uninitialized capacity or idle slots."""
    for i, row in enumerate(tensor.cpu()):
        if claims is not None and not claims[i][0][0]:
            yield [int(row[0])]
            continue
        words = row.numel()
        if words != len(FIELDS):
            if words < HEADER:
                raise ValueError("Truncated detailed FFN device record")
            used = HEADER + STRIDE * int(row[HEADER - 2])
            version = int(row[HEADER - 1])
            if version == 3:
                used += len(DEDUP_TRAILER)
            if version not in (2, 3) or not HEADER <= used <= words:
                raise ValueError("Invalid detailed FFN device record")
            row = row[:used]
        yield row.tolist()


def decode(record):
    if len(record) < len(FIELDS) or min(record) < 0:
        raise ValueError("Invalid FFN profile record")
    d = dict(zip(FIELDS, record[: len(FIELDS)], strict=True))
    if len(record) != len(FIELDS):
        groups = ceil(d["blocks"] / BLOCKS_PER_GROUP)
        tag = tuple(record[HEADER - 2 : HEADER])
        if tag == (groups, 3):
            end = HEADER + STRIDE * groups
            if len(record) != end + len(DEDUP_TRAILER):
                raise ValueError("Truncated Dispatch dedup counters")
            d.update(zip(DEDUP_TRAILER, record[end:], strict=True))
            if not (
                d["dedup_prefill"] <= d["aiv"]
                and d["cached_tokens"] <= d["rows"]
                and d["cached_tokens"] <= d["saved_reads"] <= 5 * d["cached_tokens"]
            ):
                raise ValueError("Invalid Dispatch dedup counters")
            record = record[:end]
        elif len(record) != HEADER + STRIDE * groups or tag != (groups, 2):
            raise ValueError("Invalid detailed FFN header or group count")
        d.update(zip(DETAIL_FIELDS, record[len(FIELDS) : HEADER - 2], strict=True))
        occupied = sum(d[k] for k in ACTIVITIES)
        if (
            occupied > d["aiv"]
            or not valid_subsets(d)
            or not d["drain_turns"] <= d["idle_turns"] <= d["polls"]
        ):
            raise ValueError(f"Inconsistent AIV1 activity at step {d['step']}")
        d["other"] = d["aiv"] - occupied
        # Completions are observed in posting order. Charge overlapping
        # post-to-observation intervals only once in the per-claim report.
        d["cq_pending"] = 0
        previous = 0
        for offset in range(HEADER, len(record), STRIDE):
            post, ack = record[offset + 1 : offset + 3]
            if ack:
                if not max(post, previous) <= ack <= d["aiv"]:
                    raise ValueError("Out-of-order Combine CQ observation")
                d["cq_pending"] += ack - max(post, previous)
                previous = ack
    if not (
        d["step"]
        and d["aic"]
        and d["polls"]
        and 0 < d["source_mask"] < 16
        and d["source_mask"].bit_count() <= d["width"] <= 8
        and 0 <= d["layer"] < 40
        and d["pull_begin"] <= d["pull_end"] <= d["aiv"]
        and d["push_begin"] <= d["push_end"] <= d["aiv"]
        and d["dispatch_wait"] + d["linear1_wait"] + d["ring_wait"] <= d["aic"]
        and d["pull_issue"] + d["push_issue"] <= d["aiv"]
        and d["read_cq_misses"] <= d["polls"]
        and d["peak_write_groups"] <= 3
        and d["write_window_full"] <= d["cq_misses"] <= d["polls"]
    ):
        raise ValueError(f"Inconsistent FFN counters at step {d['step']}")
    d["overlap_window"] = max(
        0, min(d["pull_end"], d["push_end"]) - max(d["pull_begin"], d["push_begin"])
    )
    d["push_tail"] = d["aiv"] + d["drain"] - d["push_end"] if d["blocks"] else 0
    for sample in ("start", "half", "end"):
        mask = d[f"pending_{sample}"]
        if mask >= 16:
            raise ValueError("Invalid pending A mask")
        d[f"other_{sample}"] = int(bool(mask & ~d["source_mask"]))
    d["new_other_half"] = int(
        bool(d["pending_half"] & ~(d["pending_start"] | d["source_mask"]))
    )
    return d


def group_samples(d, data, transport):
    """Only use distances on the same scalar clock. CQ intervals can overlap."""
    previous_post = previous_ack = 0
    for index in range(0, len(data), STRIDE):
        first, post, ack, release = data[index : index + 4]
        end = index + STRIDE
        probe, miss = data[end - 2 : end]
        number = index // STRIDE + 1
        last = index + STRIDE == len(data)
        if number == 1:
            position = "only" if last else "first"
        else:
            position = "last" if last else "middle"
        if not (
            previous_post <= first <= post <= d["push_end"]
            and (not last or post == d["push_end"])
            and (transport is None or bool(ack) == (transport == "urma"))
        ):
            raise ValueError(f"Invalid Combine post at step {d['step']} group {number}")
        previous_post = post
        row = {
            "group": number,
            "position": position,
            "group_blocks": min(
                BLOCKS_PER_GROUP, d["blocks"] - (number - 1) * BLOCKS_PER_GROUP
            ),
            "first_post_cycles": first,
            "post_cycles": post,
            "post_span_cycles": post - first,
            "first_probe_cycles": probe or None,
            "last_miss_cycles": miss or None,
            "observed_cycles": ack or None,
            "published_cycles": release or None,
        }
        if ack:
            mid = index + 4 + len(PREFIX)
            before = data[index + 4 : mid]
            after = data[mid : end - 2]
            delta = {
                k: end - start
                for k, start, end in zip(PREFIX, before, after, strict=True)
            }
            other = ack - post - sum(delta[k] for k in ACTIVITIES)
            if not (
                max(post, previous_ack) <= probe <= ack <= release <= d["aiv"]
                and (probe <= miss <= ack if miss else probe == ack)
                and all(
                    lo <= hi <= d[k]
                    for k, lo, hi in zip(PREFIX, before, after, strict=True)
                )
                and other >= 0
                and valid_subsets(delta)
            ):
                raise ValueError(
                    f"Invalid Combine CQ at step {d['step']} group {number}"
                )
            row.update(
                wait_cycles=ack - post,
                to_first_probe_cycles=probe - post,
                observation_gap_cycles=ack - (miss or post),
                publish_cycles=release - ack,
                other_cycles=other,
            )
            for k, value in delta.items():
                row[k if k in COUNTS else k + "_cycles"] = value
            previous_ack = ack
        yield row


def save_groups(folder, records):
    """Stream per-group rows, and reduce by position for tail comparisons."""
    totals = defaultdict(lambda: defaultdict(int))
    skip = {"position", "group", "first_probe_cycles", "last_miss_cycles"}
    with gzip.open(
        folder / "ffn_groups.csv.gz", "wt", newline="", compresslevel=3
    ) as f:
        writer = None
        for key, run, claim, data in records:
            labels = dict(key)
            for row in group_samples(claim, data, labels.get("combine_transport")):
                sample = dict(
                    labels,
                    run=run,
                    step=claim["step"],
                    layer=claim["layer"],
                    source_mask=claim["source_mask"],
                    **row,
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(sample))
                    writer.writeheader()
                writer.writerow(sample)
                sums = totals[key, row["position"]]
                sums["groups"] += 1
                for name, value in row.items():
                    if name not in skip and value is not None:
                        sums[name] += value
    with (folder / "ffn_group_summary.csv").open("w", newline="") as f:
        writer = None
        for (key, position), sums in sorted(totals.items()):
            count = sums.pop("groups")
            summary = dict(key, position=position, groups=count)
            for k, value in sums.items():
                summary["mean_" + k] = round(value / count, 2)
            if "wait_cycles" in sums:
                # Ratio of totals within this population of group intervals.
                for k in (*ACTIVITIES, "other", *SUBSETS):
                    summary[k + "_pct"] = round(
                        100 * sums[k + "_cycles"] / max(1, sums["wait_cycles"]), 3
                    )
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(summary))
                writer.writeheader()
            writer.writerow(summary)


class PipelineReport:
    """One sample per F claim. Never add times from different engines."""

    def __init__(self):
        self.groups = defaultdict(list)
        self.details = []
        self.level = None

    def add(self, record, *, run=1, **labels):
        d = decode(record)
        level = 2 if "idle" in d else 1
        if self.level not in (None, level) or labels.get("ffn_profile", level) != level:
            raise ValueError("Inconsistent FFN profile levels")
        self.level = level
        labels.update(width=d["width"], sources=d["source_mask"].bit_count())
        key = tuple(labels.items())
        self.groups[key].append(d)
        if level == 2:
            if labels.get("dispatch_dedup", False) != ("saved_reads" in d):
                raise ValueError("Dispatch dedup profile and configuration disagree")
            stop = HEADER + STRIDE * ceil(d["blocks"] / BLOCKS_PER_GROUP)
            self.details.append((key, run, d, array("Q", record[HEADER:stop])))

    def save(self, path):
        rows = []
        for key, samples in sorted(self.groups.items()):
            n = len(samples)
            row = dict(key, claims=n)
            totals = {k: sum(s[k] for s in samples) for k in samples[0]}
            if self.level == 2:
                if "dedup_prefill" in totals:
                    row["dedup_prefill_cycles"] = round(totals["dedup_prefill"] / n, 2)
                    row["mean_cached_tokens"] = round(totals["cached_tokens"] / n, 2)
                    row["mean_saved_reads"] = round(totals["saved_reads"] / n, 2)
                for k in (*DETAIL_FIELDS, "other", "cq_pending"):
                    name = "mean_" + k if k in COUNTS else k + "_cycles"
                    row[name] = round(totals[k] / n, 2)
            for k in TIMES:
                row[k + "_cycles"] = round(totals[k] / n, 2)
            for k in ("dispatch_wait", "linear1_wait", "ring_wait"):
                row[k + "_pct"] = round(100 * totals[k] / totals["aic"], 3)
            for k in (
                "pull_ring_misses",
                "output_misses",
                "cq_misses",
                "read_cq_misses",
                "peak_write_groups",
                "write_window_full",
                "polls",
                "blocks",
                "rows",
            ):
                row["mean_" + k] = round(totals[k] / n, 2)
            for k in ("other_start", "other_half", "other_end", "new_other_half"):
                row[k + "_pct"] = round(100 * totals[k] / n, 3)
            for k in ("aic", "dispatch_wait", "ring_wait", "push_tail"):
                values = sorted(s[k] for s in samples)
                for pct in (50, 95):
                    row[f"{k}_p{pct}_cycles"] = values[ceil(pct * n / 100) - 1]
            rows.append(row)
        if not rows:
            raise ValueError("No valid DG FFN samples")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if self.level == 2:
            save_groups(path.parent, self.details)
        print("FFN_PIPELINE", path, "claims", sum(r["claims"] for r in rows))


def add_worker(report, worker, records, phases, **labels):
    """Join device serials to live receipts in original ticket order."""
    tickets = [r for r in worker["receipts"] if r[0]]
    offset = previous = 0
    for width, record in zip(worker["claim_sizes"], records, strict=True):
        end = offset + width
        members = tickets[offset:end]
        mask = sum(1 << a for a in {r[1] // 2 for r in members})
        layer = members[0][2]
        if (
            record[0] <= previous
            or record[25:29] != [mask, sum(r[3] for r in members), layer, width]
            or any(r[2] != layer for r in members)
        ):
            raise ValueError("FFN profile and claim disagree")
        for phase, (lo, hi) in phases.items():
            if (
                not 0 <= lo <= hi <= len(tickets)
                or offset < lo < end
                or offset < hi < end
            ):
                raise ValueError("Invalid FFN profile phase boundary")
            if lo <= offset < hi:
                report.add(
                    record,
                    **labels,
                    phase=phase,
                    f_rank=worker["rank"],
                    layers="0-19" if layer < 20 else "20-39",
                )
        previous, offset = record[0], end
    if offset != len(tickets):
        raise ValueError("Missing FFN claims")
