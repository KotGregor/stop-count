#!/usr/bin/env python3
"""Summarize stop occupancy and observed crossings without long-range IDs."""

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from botreid_stop_zones import resolve_zone_config
from convert_zones import read_json, write_json
from stop_count import load_settings, read_detections
from unique_stop_count import (
    Group, approach_evidence, build_tracklets, recovered_approach, stitch_motion, write_csv,
)


def smooth(counts, fps, seconds):
    radius = 0 if seconds == 0 else max(1, round(seconds * fps / 2))
    return [
        statistics.median_low(counts[max(0, i - radius):i + radius + 1])
        for i in range(len(counts))
    ]


def summarize(values, fps, sustain_seconds):
    samples = max(1, math.ceil(sustain_seconds * fps))
    sustained = max(
        (min(values[i:i + samples]) for i in range(len(values) - samples + 1)),
        default=None,
    )
    return {
        "mean": round(statistics.mean(values), 3),
        "median": statistics.median(values),
        "peak": max(values),
        "sustained_peak": sustained,
    }


def zone_runs(observations, gap_frames):
    runs = []
    for obs in observations:
        key = obs.approach if not obs.waiting else ""
        if (not runs or runs[-1][0] != key or obs.frame - runs[-1][1][-1].frame > gap_frames):
            runs.append((key, []))
        runs[-1][1].append(obs)
    return runs


def crossing(approach, waiting, settings, fps, confirm_seconds):
    crossing_frame = waiting[0].frame
    max_gap = settings["gap_seconds"] * fps
    if not 0 < crossing_frame - approach[-1].frame <= max_gap:
        return None
    # Only observations near the boundary crossing may support it.
    nearby = [obs for obs in waiting if obs.frame - crossing_frame <= 20 * fps]
    needed = max(2, math.ceil(confirm_seconds * fps))
    if len(nearby) < needed:
        return None
    proof = approach_evidence(approach, waiting[0], settings, fps)
    method = "observed"
    if not proof:
        recent = [obs for obs in approach if crossing_frame - obs.frame <= 8 * fps]
        proof = recovered_approach(recent, nearby, settings, fps, allow_sparse=True)
        method = "recovered"
    if not proof:
        return None
    return method, nearby[needed - 1]


def observe_crossings(groups, settings, fps, confirm_seconds):
    events = []
    for key, group in sorted(groups.items()):
        runs = zone_runs(group.observations, settings["gap_seconds"] * fps)
        candidates = []
        for (before_zone, before), (after_zone, after) in zip(runs, runs[1:]):
            if not before_zone and after_zone:
                exit_approach = [replace(obs, frame=-obs.frame) for obs in reversed(after)]
                exit_waiting = [replace(obs, frame=-obs.frame) for obs in reversed(before)]
                passed = crossing(exit_approach, exit_waiting, settings, fps, confirm_seconds)
                # Observe part of the outward trajectory, not a lone noisy footpoint.
                if len(after) < max(2, math.ceil(0.5 * fps)):
                    continue
                direction, approach, edge = "departure", after_zone, after[0]
            elif before_zone and not after_zone:
                passed = crossing(before, after, settings, fps, confirm_seconds)
                direction, approach, edge = "arrival", before_zone, after[0]
            else:
                continue
            if passed is None:
                continue
            method, support = passed
            candidates.append({
                "event": direction,
                "frame": edge.frame,
                "seconds": round(edge.frame / fps, 3),
                "approach": approach,
                "local_track": key,
                "evidence": method,
                "waiting_support_frame": abs(support.frame),
                "status": "candidate",
            })
        known_waiting = not runs[0][0] and len(runs[0][1]) >= max(2, math.ceil(confirm_seconds * fps))
        for before, after in zip(candidates, candidates[1:]):
            if (before["event"] == "departure" and after["event"] == "arrival"
                    and after["frame"] - before["frame"] <= 3 * fps):
                before["status"] = after["status"] = "short_turnaround"
        for event in candidates:
            if event["status"] != "candidate":
                continue
            if event["event"] == "arrival" and known_waiting:
                event["status"] = "repeat_without_exit"
                continue
            event["status"] = "observed"
            known_waiting = event["event"] == "arrival"
        events.extend(candidates)
    return sorted(events, key=lambda row: (row["frame"], row["event"], row["local_track"]))


def interval_key(frame, fps, start):
    if start is None:
        return str(int(frame / fps // 900) * 900)
    current = start + timedelta(seconds=frame / fps)
    return current.replace(minute=current.minute // 15 * 15, second=0, microsecond=0).isoformat(sep=" ")


def save_results(output, counts, stabilized, events, fps, start, args, video):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "timeline.csv", ("frame", "seconds", "visible_in_waiting_zone", "smoothed_occupancy"), (
        (frame, round(frame / fps, 3), raw, estimate)
        for frame, (raw, estimate) in enumerate(zip(counts, stabilized))
    ))
    fields = ("event", "frame", "seconds", "approach", "local_track", "evidence", "waiting_support_frame", "status")
    write_csv(output / "flow_events.csv", fields, ((event[key] for key in fields) for event in events))
    observed = [event for event in events if event["status"] == "observed"]
    bins, flow = defaultdict(list), defaultdict(Counter)
    for frame, value in enumerate(stabilized):
        bins[interval_key(frame, fps, start)].append(value)
    for event in observed:
        flow[interval_key(event["frame"], fps, start)][event["event"]] += 1
    interval_rows = []
    for key, values in bins.items():
        stat = summarize(values, fps, args.sustain_seconds)
        interval_rows.append((key, round(len(values) / fps, 3), stat["mean"], stat["median"],
                              stat["peak"], stat["sustained_peak"], flow[key]["arrival"], flow[key]["departure"]))
    write_csv(output / "intervals.csv",
              ("interval_start", "observed_seconds", "mean", "median", "smoothed_peak", "sustained_peak", "arrivals", "departures"),
              interval_rows)
    total_flow = Counter(event["event"] for event in observed)
    stat = summarize(stabilized, fps, args.sustain_seconds)
    net_flow = total_flow["arrival"] - total_flow["departure"]
    occupancy_change = stabilized[-1] - stabilized[0]
    summary = {
        "video": video, "fps_out": fps, "frames": len(counts), "observed_seconds": round(len(counts) / fps, 3),
        "initial_smoothed": stabilized[0], "last_smoothed": stabilized[-1], "raw_peak": max(counts),
        "mean": stat["mean"], "median": stat["median"], "smoothed_peak": stat["peak"],
        "sustained_peak": stat["sustained_peak"], "sustain_seconds": args.sustain_seconds,
        "median_window_seconds": args.median_window, "observed_arrivals": total_flow["arrival"],
        "observed_departures": total_flow["departure"],
        "net_observed_flow": net_flow, "occupancy_change": occupancy_change,
        "flow_balance_residual": occupancy_change - net_flow,
        "rejected_crossing_candidates": len(events) - len(observed),
    }
    write_json(output / "timeline_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("detections", "report", "zones", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--median-window", type=float, default=1.5)
    parser.add_argument("--sustain-seconds", type=float, default=2.0)
    parser.add_argument("--confirm-wait", type=float, default=8.0, help="observed seconds in the zone required near a crossing")
    parser.add_argument("--start", type=datetime.fromisoformat, help="starting timestamp for clock-aligned intervals")
    args = parser.parse_args()
    if not all(math.isfinite(number) for number in (args.median_window, args.sustain_seconds, args.confirm_wait)):
        parser.error("time settings must be finite")
    if args.median_window < 0 or args.sustain_seconds <= 0 or not 0 < args.confirm_wait <= 20:
        parser.error("use a nonnegative median window, a positive sustained duration and 0 < confirm-wait <= 20")
    try:
        report = read_json(args.report)
        width, height, frames = (int(report[key]) for key in ("width", "height", "frames"))
        fps = float(report["fps_out"])
        if min(width, height, frames) <= 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("report must have positive width, height, frames and fps_out")
        video = report.get("video") or ""
        stem = Path(video or report.get("camera", "")).stem
        config = resolve_zone_config(read_json(args.zones), stem, allow_single_entry=True)
        if config.get("camera") and report.get("camera") and config["camera"] != report["camera"]:
            raise ValueError("camera in zones differs from report.json")
        with TemporaryDirectory() as temp:
            zones = Path(temp) / "zones.json"
            write_json(zones, config)
            settings = load_settings(zones, width, height)
        ref_w, ref_h = config["reference_size"]
        settings["exclusion_areas"] = [
            [(x * width / ref_w, y * height / ref_h) for x, y in shape]
            for shape in config.get("exclusion_areas", ())
        ]
        empty = np.empty((0, 0), dtype=np.float32)
        detections = read_detections(args.detections, settings, frames, width, height)
        histories, _, _ = build_tracklets(detections, settings, {}, empty, frames, fps, 1.2)
        counts = [0] * frames
        groups = {}
        for key, observations in histories.items():
            for obs in observations:
                counts[obs.frame] += int(obs.waiting)
            groups[key] = Group({key}, observations, {obs.frame for obs in observations})
        stitch_motion(groups, empty, fps, 3.0, [])
        events = observe_crossings(groups, settings, fps, args.confirm_wait)
        stamp = re.search(r"(\d{2}\.\d{2}\.\d{4}_\d{2}\.\d{2}\.\d{2})", video)
        start = args.start or (datetime.strptime(stamp[1], "%d.%m.%Y_%H.%M.%S") if stamp else None)
        summary = save_results(args.out, counts, smooth(counts, fps, args.median_window), events, fps, start, args, video)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
