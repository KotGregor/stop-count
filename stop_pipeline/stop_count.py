#!/usr/bin/env python3
"""Estimate stop occupancy and count observed arrivals from detections_pre.csv."""

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    source_id: str

    @property
    def x(self):
        return (self.x1 + self.x2) / 2

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return (self.x2 - self.x1) * self.height

    @property
    def foot(self):
        return (self.x, self.y2)


@dataclass
class Track:
    number: int
    observations: deque = field(default_factory=lambda: deque(maxlen=2))
    approach: str = ""
    approach_frame: int = -1
    approach_point: tuple = (0, 0)
    approach_hits: int = 0
    entry_frame: int | None = None
    entry_source: str = ""
    inside_hits: int = 0
    observed_inside: bool = False
    emitted: bool = False


def contains(polygon, point):
    x, y = point
    inside = False
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if abs(cross) <= 1e-7 and min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by):
            return True
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def duplicate(a, b):
    overlap = max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    smaller_height = min(a.height, b.height)
    return (
        overlap >= 0.78 * min(a.area, b.area)
        and abs(a.x - b.x) <= 0.08 * smaller_height
        and abs(a.y1 - b.y1) <= 0.10 * smaller_height
    )


def deduplicate(detections):
    kept = []
    for detection in sorted(detections, key=lambda item: (-item.confidence, -item.area)):
        if not any(duplicate(detection, previous) for previous in kept):
            kept.append(detection)
    return kept


def match_cost(track, frame, detection, fps):
    last_frame, last = track.observations[-1]
    elapsed = (frame - last_frame) / fps
    height = (last.height + detection.height) / 2
    predicted_x, predicted_top, predicted_bottom = last.x, last.y1, last.y2
    if len(track.observations) == 2:
        old_frame, old = track.observations[0]
        scale = 0.4 * min((frame - last_frame) / (last_frame - old_frame), 1.5)
        predicted_x += (last.x - old.x) * scale
        predicted_top += (last.y1 - old.y1) * scale
        predicted_bottom += (last.y2 - old.y2) * scale
    head = math.hypot(predicted_x - detection.x, predicted_top - detection.y1) / height
    foot = math.hypot(predicted_x - detection.x, predicted_bottom - detection.y2) / height
    movement = math.hypot(last.x - detection.x, last.y1 - detection.y1) / height
    limit = 0.28 + 0.34 * elapsed
    if movement > limit or head > limit:
        return math.inf
    size_change = abs(math.log(last.height / detection.height))
    cost = 0.65 * head + 0.20 * min(foot, 0.9) + 0.15 * size_change + 0.09 * elapsed
    if last.source_id and detection.source_id == last.source_id:
        cost -= 0.035
    return cost


def associate(active, detections, frame, fps):
    if not active or not detections:
        return {}
    # Each track may instead stay unmatched at this cost. A weak match
    # cannot force the rest of the frame into a chain of ID switches.
    unmatched = 0.62
    costs = [
        [min(match_cost(track, frame, detection, fps), 2 * unmatched) for detection in detections]
        + [unmatched] * len(active)
        for track in active
    ]
    assignments = minimum_cost_assignment(costs)
    return {column: track for track, column in zip(active, assignments) if column < len(detections)}


def minimum_cost_assignment(costs):
    """Rectangular Hungarian assignment, with at least as many columns as rows."""
    rows, columns = len(costs), len(costs[0])
    row_potential = [0.0] * (rows + 1)
    column_potential = [0.0] * (columns + 1)
    owner = [0] * (columns + 1)
    predecessor = [0] * (columns + 1)
    for row in range(1, rows + 1):
        owner[0] = row
        current = 0
        slack = [math.inf] * (columns + 1)
        visited = [False] * (columns + 1)
        while True:
            visited[current] = True
            owner_row = owner[current]
            delta, following = math.inf, 0
            for col in range(1, columns + 1):
                if visited[col]:
                    continue
                reduced = costs[owner_row - 1][col - 1] - row_potential[owner_row] - column_potential[col]
                if reduced < slack[col]:
                    slack[col], predecessor[col] = reduced, current
                if slack[col] < delta:
                    delta, following = slack[col], col
            for col in range(columns + 1):
                if visited[col]:
                    row_potential[owner[col]] += delta
                    column_potential[col] -= delta
                else:
                    slack[col] -= delta
            current = following
            if owner[current] == 0:
                break
        while current:
            previous = predecessor[current]
            owner[current] = owner[previous]
            current = previous

    result = [0] * rows
    for col, row in enumerate(owner[1:]):
        if row:
            result[row - 1] = col
    return result


def update_arrival(track, detection, frame, inside, approach, settings, fps):
    if track.emitted:
        return None
    if not inside:
        if track.entry_frame is not None or track.observed_inside:
            track.entry_frame = None
            track.approach = ""
            track.approach_hits = 0
            track.inside_hits = 0
            return None
        if approach:
            if track.approach != approach:
                track.approach = approach
                track.approach_point = detection.foot
                track.approach_hits = 0
            track.approach_frame = frame
            track.approach_hits += 1
        return None
    if track.entry_frame is None:
        progress = math.dist(track.approach_point, detection.foot) / detection.height
        if (
            not track.observed_inside
            and track.approach_hits >= 2
            and (frame - track.approach_frame) / fps <= settings["gap_seconds"]
            and progress >= 0.35
        ):
            track.entry_frame = frame
            track.entry_source = detection.source_id
        track.observed_inside = True
    if track.entry_frame is None:
        return None
    if (frame - track.entry_frame) / fps > settings["confirmation_window_seconds"]:
        track.entry_frame = None
        return None
    track.inside_hits += 1
    if track.inside_hits < max(2, math.ceil(settings["dwell_seconds"] * fps)):
        return None
    track.emitted = True
    return {
        "entry_frame": track.entry_frame,
        "confirmed_frame": frame,
        "local_track": track.number,
        "source_id_at_entry": track.entry_source,
        "approach": track.approach,
    }


def read_detections(path, settings, frame_count, width, height):
    by_frame = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        fields = {"frame", "track_id", "label", "conf", "x1", "y1", "x2", "y2"}
        if not fields.issubset(rows.fieldnames or ()):
            raise ValueError("Expected detections_pre.csv with columns: " + ", ".join(sorted(fields)))
        for row in rows:
            if row["label"].strip().lower() not in {"person", "человек", "люди", "pedestrian"}:
                continue
            frame = int(row["frame"])
            if not 0 <= frame < frame_count:
                raise ValueError(f"Frame {frame} is outside the report's frame range")
            detection = Detection(
                float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]),
                float(row["conf"]), row["track_id"],
            )
            if not all(math.isfinite(value) for value in (
                detection.x1, detection.y1, detection.x2, detection.y2, detection.confidence
            )):
                raise ValueError(f"Non-finite detection in frame {frame}")
            if (
                detection.confidence >= settings["min_confidence"]
                and 0 <= detection.x1 < detection.x2 <= width + 1
                and 0 <= detection.y1 < detection.y2 <= height + 1
                and detection.area >= settings["scaled_min_area"]
            ):
                by_frame[frame].append(detection)
    return by_frame


def analyze(by_frame, settings, fps, frame_count):
    visible, events, active = [], [], []
    next_number = 1
    duplicates = 0
    waiting = settings["waiting_area"]
    approaches = settings["approaches"]
    for frame in range(frame_count):
        in_view = []
        for detection in by_frame.get(frame, ()):
            inside = contains(waiting, detection.foot)
            approach = next((name for name, polygon in approaches.items() if contains(polygon, detection.foot)), "")
            if inside or approach:
                in_view.append((detection, inside, approach))
        flags = {item[0]: item[1:] for item in in_view}
        detections = deduplicate(item[0] for item in in_view)
        duplicates += len(in_view) - len(detections)
        visible.append(sum(flags[detection][0] for detection in detections))
        active = [track for track in active if (frame - track.observations[-1][0]) / fps <= settings["gap_seconds"]]
        matches = associate(active, detections, frame, fps)
        for index, detection in enumerate(detections):
            inside, approach = flags[detection]
            track = matches.get(index)
            if track is None:
                track = Track(next_number)
                next_number += 1
                active.append(track)
            track.observations.append((frame, detection))
            event = update_arrival(track, detection, frame, inside, approach, settings, fps)
            if event is not None:
                events.append(event)
    radius = round(settings["smoothing_seconds"] * fps / 2)
    occupancy = [
        statistics.median_low(visible[max(0, frame - radius):min(frame_count, frame + radius + 1)])
        for frame in range(frame_count)
    ]
    return visible, occupancy, sorted(events, key=lambda event: event["entry_frame"]), duplicates


def load_settings(config_path, width, height):
    settings = json.loads(config_path.read_text(encoding="utf-8-sig"))
    ref_w, ref_h = settings["reference_size"]
    if ref_w <= 0 or ref_h <= 0 or abs((width / height) / (ref_w / ref_h) - 1) > 0.02:
        raise ValueError("Frame aspect ratio differs from the calibration. Check the configured polygons.")
    if not 0 <= settings["min_confidence"] <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    for name in ("min_area_at_reference", "gap_seconds", "dwell_seconds", "confirmation_window_seconds", "smoothing_seconds"):
        if not math.isfinite(settings[name]) or settings[name] < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if settings["gap_seconds"] <= 0 or settings["dwell_seconds"] > settings["confirmation_window_seconds"]:
        raise ValueError("Check gap_seconds and the dwell confirmation window")

    def scale(polygon):
        if len(polygon) < 3 or any(not (0 <= x <= ref_w and 0 <= y <= ref_h) for x, y in polygon):
            raise ValueError("Each zone needs at least three points inside the reference image")
        return [(x * width / ref_w, y * height / ref_h) for x, y in polygon]

    settings["waiting_area"] = scale(settings["waiting_area"])
    if not settings["approaches"]:
        raise ValueError("Configure at least one observable approach")
    settings["approaches"] = {name: scale(polygon) for name, polygon in settings["approaches"].items()}
    settings["scaled_min_area"] = settings["min_area_at_reference"] * width * height / (ref_w * ref_h)
    return settings


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def write_results(path, report, fps, start, visible, occupancy, events, duplicates):
    def clock(frame):
        return start + timedelta(seconds=frame / fps) if start is not None else None

    def minute_bucket(frame):
        timestamp = clock(frame)
        if timestamp is None:
            return str(int(frame / fps // 900) * 900)
        return timestamp.replace(minute=timestamp.minute // 15 * 15, second=0, microsecond=0).isoformat(sep=" ")

    path.mkdir(parents=True, exist_ok=True)
    occupancy_rows = []
    bins = defaultdict(list)
    for frame, (count, estimate) in enumerate(zip(visible, occupancy)):
        timestamp = clock(frame)
        occupancy_rows.append({
            "frame": frame, "seconds": round(frame / fps, 3),
            "time": timestamp.isoformat(sep=" ", timespec="milliseconds") if timestamp else "",
            "visible_in_waiting_area": count, "estimated_occupancy": estimate,
        })
        bins[minute_bucket(frame)].append(estimate)
    arrivals_by_bin = defaultdict(int)
    for event in events:
        timestamp = clock(event["entry_frame"])
        event["entry_seconds"] = round(event["entry_frame"] / fps, 3)
        event["entry_time"] = timestamp.isoformat(sep=" ", timespec="milliseconds") if timestamp else ""
        arrivals_by_bin[minute_bucket(event["entry_frame"])] += 1
    write_csv(path / "occupancy_frames.csv", ("frame", "seconds", "time", "visible_in_waiting_area", "estimated_occupancy"), occupancy_rows)
    write_csv(path / "arrivals.csv",
              ("entry_frame", "entry_seconds", "entry_time", "confirmed_frame", "local_track", "source_id_at_entry", "approach"), events)
    write_csv(path / "occupancy_15min.csv", ("interval_start", "observed_frames", "mean", "median", "peak", "confirmed_arrivals"), (
        {"interval_start": key, "observed_frames": len(values), "mean": round(statistics.mean(values), 3),
         "median": statistics.median(values), "peak": max(values), "confirmed_arrivals": arrivals_by_bin[key]}
        for key, values in bins.items()
    ))
    summary = {
        "camera": report.get("camera"),
        "processed_fps": fps,
        "frames": len(visible),
        "initial_visible": visible[0],
        "initial_estimated_occupancy": occupancy[0],
        "median_occupancy": statistics.median(occupancy),
        "peak_occupancy": max(occupancy),
        "confirmed_arrivals": len(events),
        "duplicate_boxes_removed": duplicates,
    }
    (path / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", required=True, type=Path, help="Original detections_pre.csv")
    parser.add_argument("--report", required=True, type=Path, help="report.json from the same detection run")
    parser.add_argument("--zones", required=True, type=Path, help="Camera geometry and thresholds")
    parser.add_argument("--out", required=True, type=Path, help="Directory for new CSV and JSON results")
    parser.add_argument("--start", type=datetime.fromisoformat, help="ISO video start, if missing from the filename")
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        fps, frame_count = float(report["fps_out"]), int(report["frames"])
        width, height = int(report["width"]), int(report["height"])
        if not math.isfinite(fps) or fps <= 0 or min(frame_count, width, height) <= 0:
            raise ValueError("Invalid fps_out, frames, width or height in report.json")
        settings = load_settings(args.zones, width, height)
        if settings.get("camera") and report.get("camera") and settings["camera"] != report["camera"]:
            raise ValueError("Camera name in --zones differs from report.json")
        video_start = re.search(r"(\d{2}\.\d{2}\.\d{4}_\d{2}\.\d{2}\.\d{2})", report.get("video", ""))
        start = args.start or (datetime.strptime(video_start[1], "%d.%m.%Y_%H.%M.%S") if video_start else None)
        data = read_detections(args.detections, settings, frame_count, width, height)
        visible, occupancy, events, duplicates = analyze(data, settings, fps, frame_count)
        summary = write_results(args.out, report, fps, start, visible, occupancy, events, duplicates)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
