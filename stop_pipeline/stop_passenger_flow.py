#!/usr/bin/env python3
"""Count waiting, boarding, alighting, walking departures and people passing the stop."""

import argparse
from bisect import bisect_left, bisect_right
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from botreid_stop_zones import resolve_zone_config
from convert_zones import polygon, read_json, write_json
from stop_count import Detection, contains, deduplicate, load_settings, minimum_cost_assignment, read_detections
from stop_timeline import interval_key, smooth, summarize
from unique_stop_count import (
    Group, Observation, boundary_distance, build_tracklets, load_features, stitch_appearance, stitch_motion,
    update_gallery, write_csv,
)


@dataclass(frozen=True)
class BusStop:
    number: int
    start: int
    end: int
    last_seen: int
    box: Detection


@dataclass(frozen=True)
class Event:
    person: int
    kind: str
    frame: int
    detection: Detection
    evidence: str
    bus: int | None = None


@dataclass(frozen=True)
class GroupMovement:
    gate: str
    crossings: tuple
    nearby_buses: tuple


@dataclass(frozen=True)
class BoardingArea:
    points: list
    bus_foot_area: list | None = None


@dataclass(frozen=True)
class BusMovement:
    bus: int
    person: int
    direction: str
    first: Observation
    last: Observation
    score: float

    @property
    def near(self):
        return self.last if self.direction == "toward_bus" else self.first


STOP_EVENTS = ("boarded_probable", "alighted_probable", "left_on_foot")
KINDS = (*STOP_EVENTS, "passed_by", "unresolved_departure")


def read_buses(path, frames):
    detections = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["label"].strip().lower() != "bus":
                continue
            confidence = float(row["conf"])
            if not math.isfinite(confidence) or confidence < 0.30:
                continue
            frame = int(row["frame"])
            coords = [float(row[key]) for key in ("x1", "y1", "x2", "y2")]
            if (not 0 <= frame < frames or not all(map(math.isfinite, coords))
                    or coords[0] >= coords[2] or coords[1] >= coords[3]):
                raise ValueError(f"Invalid bus detection in frame {frame}")
            detections[frame].append(Detection(*coords, confidence, ""))
    return detections


def box_overlap(a, b):
    w = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    h = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return w * h / (a.area + b.area - w * h)


def link_buses(detections, fps):
    tracks, active = [], []
    for frame, boxes in sorted(detections.items()):
        boxes = deduplicate(boxes)
        active = [track for track in active if frame - track[-1][0] <= 2.25 * fps]
        costs = [[1 - box_overlap(track[-1][1], box) for box in boxes] for track in active]
        assignment = minimum_cost_assignment([row + [0.82] * len(active) for row in costs]) if active else ()
        used = set()
        for track, index in zip(active, assignment):
            if index < len(boxes):
                track.append((frame, boxes[index]))
                used.add(index)
        for index, box in enumerate(boxes):
            if index not in used:
                track = [(frame, box)]
                active.append(track)
                tracks.append(track)
    return tracks


def still_runs(track, fps, duration):
    """Find sustained stable windows. A single detection gap cannot establish a stop."""
    first_index = 0
    run = None
    for last_index, (frame, box) in enumerate(track):
        while first_index + 1 < last_index and frame - track[first_index + 1][0] >= duration * fps:
            first_index += 1
        first_frame = track[first_index][0]
        if frame - first_frame < duration * fps:
            continue
        window = track[first_index:last_index + 1]
        if len(window) < max(3, math.ceil(duration * fps * 0.55)):
            continue
        if min(box_overlap(box, other) for _, other in window) < 0.82:
            continue
        if run is None or first_index > run[1]:
            if run is not None:
                yield track[run[0]:run[1] + 1]
            run = first_index, last_index
        else:
            run = run[0], last_index
    if run is not None:
        yield track[run[0]:run[1] + 1]


def bus_stops(detections, fps, waiting, service_area, height, min_stop):
    stops = []
    for track in link_buses(detections, fps):
        stationary = []
        for run in still_runs(track, fps, min_stop):
            if (stationary and run[0][0] - stationary[-1][-1][0] <= 3.25 * fps
                    and box_overlap(stationary[-1][-1][1], run[0][1]) >= 0.75):
                stationary[-1].extend(run)
            else:
                stationary.append(run)
        for run in stationary:
            coordinates = [median(getattr(box, key) for _, box in run) for key in ("x1", "y1", "x2", "y2")]
            box = Detection(*coordinates, 1, "")
            points = [(box.x1 + fraction * (box.x2 - box.x1), box.y2)
                      for fraction in (0, 0.25, 0.5, 0.75, 1)]
            if service_area:
                near = any(contains(service_area, point) for point in points)
            else:
                near = any(contains(waiting, point) or boundary_distance(point, waiting) <= 0.09 * height
                           for point in points)
            if near:
                stops.append((run[0][0], run[-1][0], track[-1][0], box))
    return [BusStop(index, *stop) for index, stop in
            enumerate(sorted(stops, key=lambda row: (row[0], row[3].x)), 1)]


def bus_distance(observation, bus):
    x, y = observation.box.foot
    box = bus.box
    # The lower portion of the box approximates the kerb/doors in image coordinates.
    return math.hypot(max(box.x1 - x, 0, x - box.x2),
                      max(box.y2 - 0.2 * box.height - y, 0, y - box.y2))


def sessions(observations, fps):
    start = 0
    for index in range(1, len(observations)):
        if observations[index].frame - observations[index - 1].frame > 3 * fps:
            yield observations[start:index]
            start = index
    yield observations[start:]


def directed_at_bus(points, bus):
    """Points ordered from farther away to the bus edge, in either direction in time."""
    if len(points) < 3:
        return False
    far, near = points[0], points[-1]
    distances = [bus_distance(obs, bus) for obs in points]
    height = median(obs.box.height for obs in points)
    return (distances[-1] <= 0.40 * height
            and median(distances[:max(1, len(points) // 3)]) - distances[-1] >= 0.32 * height
            and math.dist(far.box.foot, near.box.foot) >= 0.38 * height
            and any(obs.waiting or obs.approach for obs in points))


def waiting_hits(observations, fps, duration):
    hits = [obs for obs in observations if obs.waiting]
    return (len(hits) >= max(2, math.ceil(duration * fps * 0.6))
            and hits[-1].frame - hits[0].frame + 1 >= duration * fps)


def pedestrian_gate(obs, exit_areas, width, height):
    if exit_areas:
        return next((f"area_{index}" for index, area in enumerate(exit_areas, 1)
                     if contains(area, obs.box.foot)), "")
    x, y = obs.box.foot
    if x <= 0.09 * width:
        return "left"
    if x >= 0.91 * width:
        return "right"
    return "bottom" if y >= 0.98 * height else ""


def walking_departures(person, observations, buses, waiting, exit_areas, size, fps, frames, min_wait):
    for index, (before, after) in enumerate(zip(observations, observations[1:]), 1):
        if not before.waiting or after.waiting:
            continue
        recent = [obs for obs in observations[:index] if before.frame - obs.frame <= 30 * fps]
        if not waiting_hits(recent, fps, min_wait):
            continue
        if frames - 1 - after.frame < 4 * fps:
            continue
        outbound = [obs for obs in observations[index:] if obs.frame - after.frame <= 8 * fps]
        if any(obs.waiting for obs in outbound):
            continue
        edge = next((obs for obs in outbound if pedestrian_gate(obs, exit_areas, *size)), None)
        if edge is None:
            continue
        inbound = [obs for obs in recent if obs.waiting and 0 < before.frame - obs.frame <= 3 * fps]
        if (not inbound or (not exit_areas and boundary_distance(edge.box.foot, waiting) < 0.12 * edge.box.height)
                or math.dist(inbound[0].box.foot, edge.box.foot) < 0.65 * edge.box.height):
            continue
        if any(bus.start - fps <= after.frame <= bus.last_seen + 4 * fps
               and any(bus_distance(obs, bus) <= 0.65 * obs.box.height for obs in outbound)
               for bus in buses):
            continue
        yield Event(person, "left_on_foot", edge.frame, edge.box, "observed_path_to_pedestrian_exit")


def pedestrian_pass(person, path, buses, waiting, exit_areas, size, fps, min_wait):
    # A fragment that first appears by the bench cannot establish a complete pass.
    start = path[0]
    entry = pedestrian_gate(start, exit_areas, *size)
    if not entry or start.waiting:
        return None
    for index, edge in enumerate(path[2:], 2):
        elapsed = (edge.frame - start.frame) / fps
        if elapsed > 30:
            break
        exit_gate = pedestrian_gate(edge, exit_areas, *size)
        if elapsed < 1.5 or edge.waiting or not exit_gate or exit_gate == entry:
            continue
        passage = path[:index + 1]
        inside = [obs for obs in passage if obs.waiting]
        if len(inside) >= math.ceil(min_wait * fps * 0.6) or waiting_hits(path, fps, min_wait):
            return None
        height = median(obs.box.height for obs in passage)
        if math.dist(start.box.foot, edge.box.foot) < height:
            continue
        if not any(obs.waiting or obs.approach or boundary_distance(obs.box.foot, waiting) <= 0.35 * obs.box.height
                   for obs in passage[1:-1]):
            continue
        if any(bus.start <= obs.frame <= bus.last_seen and bus_distance(obs, bus) <= 0.4 * obs.box.height
               for bus in buses for obs in passage):
            continue
        return Event(person, "passed_by", edge.frame, edge.box, f"pedestrian_crossing_{entry}_to_{exit_gate}")
    return None


def queue_door_evidence(path, bus, areas, fps):
    # Ignore the truncated body box sometimes emitted in the last frame at the door.
    tail = [obs for obs in path if path[-1].frame - obs.frame <= 8 * fps]
    height = median(obs.box.height for obs in tail)
    stable = [obs for obs in tail if obs.box.height >= 0.65 * height]
    edge = stable[-1]
    if (edge.frame < bus.start - fps or edge.frame > bus.end + fps
            or path[-1].frame - edge.frame > 2 * fps or bus_distance(edge, bus) > 1.9 * height):
        return None
    for door in areas:
        if door.bus_foot_area and not contains(door.bus_foot_area, bus.box.foot):
            continue
        area = door.points
        if not contains(area, edge.box.foot):
            continue
        previous = [obs for obs in stable if obs.approach and obs.frame < edge.frame]
        center = tuple(sum(p[axis] for p in area) / len(area) for axis in (0, 1))
        near = math.dist(edge.box.foot, center)
        if len(previous) >= 2 and max(math.dist(obs.box.foot, center) for obs in previous) - near >= 0.18 * height:
            return edge, True
        at_door = [obs for obs in stable if contains(area, obs.box.foot)]
        if (len(at_door) >= max(3, math.ceil(fps))
                and edge.frame - at_door[0].frame >= fps
                and math.dist(at_door[0].box.foot, edge.box.foot) >= 0.13 * height):
            return edge, False
    return None


def passenger_events(groups, buses, waiting, exit_areas, size, fps, frames, min_wait, boarding_areas=()):
    events = []
    for person, group in groups.items():
        sequence = group.observations
        for path in sessions(sequence, fps):
            first, last = path[0], path[-1]
            walk = list(walking_departures(person, path, buses, waiting, exit_areas, size, fps, frames, min_wait))
            # A complete nearby reappearance can disprove a boarding or a new alighting.
            later = next((obs for obs in sequence if obs.frame > last.frame), None)
            earlier = next((obs for obs in reversed(sequence) if obs.frame < first.frame), None)
            walk = [event for event in walk if later is None or not later.waiting or later.frame - event.frame > 8 * fps]
            alight, board, possible, early, door_review = [], [], [], [], []
            tail = [obs for obs in path if last.frame - obs.frame <= 7 * fps]
            head = [obs for obs in path if obs.frame - first.frame <= 7 * fps]
            waited = waiting_hits(path, fps, min_wait)
            for bus in buses:
                departure_observed = (frames - 1 - bus.last_seen >= 4 * fps
                                      and (later is None or later.frame > bus.last_seen + 8 * fps))
                if (bus.start <= first.frame <= bus.end and first.frame >= 2 * fps
                        and (earlier is None or earlier.frame < bus.start - 5 * fps)
                        and directed_at_bus(head[::-1], bus)):
                    alight.append(bus)
                if (waited and bus.start <= last.frame <= bus.last_seen + 4 * fps
                        and bus_distance(last, bus) <= 0.65 * last.box.height):
                    possible.append(bus)
                    if (last.frame <= bus.end + fps and departure_observed
                            and directed_at_bus(tail, bus)):
                        board.append((bus, last, "toward_stopped_bus_no_reappearance"))
                if boarding_areas and departure_observed and bus.start - fps <= last.frame <= bus.end + fps:
                    evidence = queue_door_evidence(path, bus, boarding_areas, fps)
                    if evidence is not None:
                        edge, approached = evidence
                        if approached and not any(candidate[0] == bus for candidate in board):
                            board.append((bus, edge, "queue_to_marked_door_no_reappearance"))
                            if bus not in possible:
                                possible.append(bus)
                        elif not approached:
                            door_review.append((bus, edge))
                if (waited and departure_observed and 0 < bus.start - last.frame <= 2.2 * fps
                        and len(tail) >= 2 and bus_distance(last, bus) <= 2.6 * last.box.height
                        and max(bus_distance(obs, bus) for obs in tail) - bus_distance(last, bus)
                        >= 0.40 * last.box.height):
                    early.append(bus)
            if len(alight) == 1:
                events.append(Event(person, "alighted_probable", first.frame, first.box,
                                    "from_stopped_bus_toward_stop", alight[0].number))
            if len(board) == 1 and len(possible) == 1:
                bus, edge, evidence = board[0]
                events.append(Event(person, "boarded_probable", edge.frame, edge.box, evidence, bus.number))
            elif possible and not walk:
                reappeared = later is not None and later.frame - last.frame <= 15 * fps
                if not reappeared:
                    reason = ("multiple_possible_buses" if len(possible) > 1 else
                              "bus_nearby_incomplete_evidence")
                    events.append(Event(person, "unresolved_departure", last.frame, last.box,
                                        reason, possible[0].number if len(possible) == 1 else None))
            elif len(door_review) == 1 and not walk and not alight:
                bus, edge = door_review[0]
                events.append(Event(person, "unresolved_departure", edge.frame, edge.box,
                                    "track_lost_in_marked_door_area", bus.number))
            elif len(early) == 1 and not walk:
                events.append(Event(person, "unresolved_departure", last.frame, last.box,
                                    "toward_bus_before_stop_track_lost", early[0].number))
            if not (walk or alight or possible or early or door_review):
                passed = pedestrian_pass(person, path, buses, waiting, exit_areas, size, fps, min_wait)
                if passed is not None:
                    events.append(passed)
            events.extend(walk)
    # A single continuous detector ID can split into several counting tracklets.
    # Count its latest approach at this bus and prefer positive evidence over a review.
    linked_departures = {}
    distinct_events = []
    for event in events:
        source_id = event.detection.source_id
        if not event.bus or not source_id or event.kind not in {"boarded_probable", "unresolved_departure"}:
            distinct_events.append(event)
            continue
        key = event.bus, source_id
        previous = linked_departures.get(key)
        if (previous is None
                or (event.kind == "boarded_probable", event.frame)
                > (previous.kind == "boarded_probable", previous.frame)):
            linked_departures[key] = event
    distinct_events.extend(linked_departures.values())
    return sorted(distinct_events, key=lambda event: (event.frame, event.kind, event.person))


def waiting_at(frame, groups, fps):
    # Require repeated observations close to the snapshot and allow a short missed box.
    people = set()
    for key, group in groups.items():
        nearby = [obs for obs in group.observations if 0 <= frame - obs.frame < 2.5 * fps]
        if (nearby and nearby[-1].waiting and frame - nearby[-1].frame <= fps
                and sum(obs.waiting for obs in nearby) >= max(2, math.ceil(fps))
                and sum(obs.waiting for obs in nearby) > len(nearby) / 2):
            people.add(key)
    return people


def gate_crossings(groups, gate, waiting, fps):
    (ax, ay), (bx, by) = gate
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)

    def signed_distance(obs):
        x, y = obs.box.foot
        return (dy * (x - ax) - dx * (y - ay)) / length

    for person, group in groups.items():
        last_crossing = -math.inf
        for path in sessions(group.observations, fps):
            distances = [signed_distance(obs) for obs in path]
            for index in range(1, len(path)):
                edge = path[index]
                if not distances[index - 1] < 0 <= distances[index] or edge.frame - last_crossing <= 8 * fps:
                    continue
                x, y = edge.box.foot
                along = ((x - ax) * dx + (y - ay) * dy) / length
                if not 0 <= along <= length:
                    continue
                recent = [obs for obs in path[max(0, index - math.ceil(3 * fps) - 1):index]
                          if edge.frame - obs.frame <= 3 * fps]
                if (len(recent) < 2 or min(map(signed_distance, recent)) > -0.30 * edge.box.height
                        or not any(obs.waiting or obs.approach
                                   or boundary_distance(obs.box.foot, waiting) <= 0.35 * obs.box.height
                                   for obs in recent)):
                    continue
                following = [j for j in range(index, min(len(path), index + math.ceil(1.5 * fps) + 1))
                             if path[j].frame - edge.frame <= 1.5 * fps]
                if max(distances[j] for j in following) < 0.10 * edge.box.height:
                    continue
                last_crossing = edge.frame
                yield person, edge


def group_movements(groups, gates, buses, waiting, fps):
    movements = []
    for name, gate in gates.items():
        hits = sorted(gate_crossings(groups, gate, waiting, fps), key=lambda pair: pair[1].frame)
        index = 0
        while index < len(hits):
            first = hits[index][1].frame
            end = index + 1
            while end < len(hits) and hits[end][1].frame - first <= 7 * fps:
                end += 1
            batch = hits[index:end]
            if len({person for person, _ in batch}) < 3:
                index += 1
                continue
            last = batch[-1][1].frame
            matching = tuple(bus.number for bus in buses
                             if first <= bus.last_seen + 3 * fps and last >= bus.start - 3 * fps
                             and any(bus_distance(obs, bus) <= obs.box.height for _, obs in batch))
            movements.append(GroupMovement(name, tuple(batch), matching))
            index = end
    return sorted(movements, key=lambda movement: movement.crossings[0][1].frame)


def directional_bus_movements(groups, buses, fps):
    """Count visible approaches and movements away, independently of boarding."""
    candidates = []
    for person, group in groups.items():
        path = group.observations
        frames = [obs.frame for obs in path]
        for bus in buses:
            begin = bisect_left(frames, bus.start - 12 * fps)
            end = bisect_right(frames, min(bus.last_seen, bus.end + 3 * fps) + 5 * fps)
            if end - begin < 3:
                continue
            best = {}
            for segment in sessions(path[begin:end], fps):
                distances = [bus_distance(obs, bus) for obs in segment]
                times = [obs.frame for obs in segment]
                for i in range(2, len(segment)):
                    last = segment[i]
                    left = bisect_left(times, last.frame - 8 * fps, 0, i)
                    # Sample four durations so both brief exits and slow queues qualify.
                    for duration in (0.8, 2, 4, 7):
                        j = bisect_right(times, last.frame - duration * fps, left, i - 1) - 1
                        if j < left:
                            continue
                        first = segment[j]
                        height = (first.box.height + last.box.height) / 2
                        if min(first.box.height, last.box.height) < 0.44 * height:
                            continue
                        start_distance = median(distances[j:min(i, j + 3)])
                        end_distance = median(distances[max(j + 1, i - 2):i + 1])
                        gain = (start_distance - end_distance) / height
                        toward = gain > 0
                        near, far = (last, first) if toward else (first, last)
                        close = min(start_distance, end_distance) / height
                        if (close > 0.72 or abs(gain) < 0.62
                                or math.dist(first.box.foot, last.box.foot) < 0.65 * height
                                or not (far.waiting or far.approach)):
                            continue
                        if toward and not bus.start - 5 * fps <= near.frame <= bus.end + 2 * fps:
                            continue
                        if not toward and not bus.start - fps <= near.frame <= bus.end + 2 * fps:
                            continue
                        direction = "toward_bus" if toward else "away_from_bus"
                        score = min(abs(gain), 2.5) - close - 0.012 * abs(near.frame - bus.start) / fps
                        candidate = BusMovement(bus.number, person, direction, first, last, score)
                        if direction not in best or score > best[direction].score:
                            best[direction] = candidate
            candidates.extend(best.values())
    selected = []
    for candidate in sorted(candidates, key=lambda item: -item.score):
        near = candidate.near
        if any(old.direction == candidate.direction
               and (old.person == candidate.person
                    or (near.box.source_id and near.box.source_id == old_near.box.source_id))
               and (old.bus == candidate.bus or abs(near.frame - old_near.frame) <= 5 * fps)
               for old, old_near in selected):
            continue
        selected.append((candidate, near))
    return sorted((item for item, _ in selected), key=lambda item: item.near.frame)


def save_results(args, report, groups, detections, buses, events, movements, bus_movements, raw, fps, start, links):
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    frames = len(raw)
    time_series = smooth(raw, fps, 1.5)
    camera = report.get("camera") or Path(report.get("video") or "").stem
    bins = defaultdict(list)
    for frame in range(frames):
        bins[interval_key(frame, fps, start)].append(frame)
    by_interval, overall = defaultdict(lambda: defaultdict(set)), defaultdict(set)
    for event in events:
        by_interval[interval_key(event.frame, fps, start)][event.kind].add(event.person)
        overall[event.kind].add(event.person)
    movements_by_interval = defaultdict(list)
    for movement in movements or ():
        key = interval_key(movement.crossings[0][1].frame, fps, start)
        movements_by_interval[key].append(movement)
    directional_by_interval = defaultdict(Counter)
    directional_by_bus = defaultdict(Counter)
    directional_by_minute = defaultdict(Counter)
    for move in bus_movements:
        directional_by_interval[interval_key(move.near.frame, fps, start)][move.direction] += 1
        directional_by_bus[move.bus][move.direction] += 1
        directional_by_minute[int(move.near.frame / fps // 60)][move.direction] += 1
    rows, snapshots = [], {}
    for key, observed in bins.items():
        data = by_interval[key]
        wait = waiting_at(observed[-1], groups, fps)
        snapshots[key] = wait
        unique = wait.union(*(data[kind] for kind in STOP_EVENTS))
        occupancy = summarize([time_series[frame] for frame in observed], fps, 2.0)
        rows.append((key, round(len(observed) / fps, 3), len(observed) / fps < 900 - 1e-6,
                     occupancy["mean"], len(wait), time_series[observed[-1]], occupancy["peak"],
                     occupancy["sustained_peak"], *(len(data[kind]) for kind in KINDS), len(unique),
                     None if movements is None else len(movements_by_interval[key]), camera,
                     directional_by_interval[key]["toward_bus"], directional_by_interval[key]["away_from_bus"]))
    write_csv(output / "passengers_15min.csv",
              ("interval_start", "observed_seconds", "partial_interval", "mean_waiting", "waiting_at_end",
               "smoothed_occupancy_at_end", "smoothed_peak_waiting", "sustained_peak_waiting",
               *KINDS, "unique_people_in_four_categories", "groups_toward_edge", "camera",
               "toward_bus", "away_from_bus"), rows)
    write_csv(output / "bus_directions.csv",
              ("bus_id", "person_id", "direction", "event_seconds", "start_seconds", "end_seconds",
               "from_x", "from_y", "to_x", "to_y"),
              ((move.bus, move.person, move.direction, round(move.near.frame / fps, 3), round(move.first.frame / fps, 3),
                round(move.last.frame / fps, 3),
                *(round(value, 1) for obs in (move.first, move.last) for value in obs.box.foot))
               for move in bus_movements))
    write_csv(output / "bus_directions_by_stop.csv",
              ("bus_id", "stop_start_seconds", "stop_end_seconds", "toward_bus", "away_from_bus"),
              ((bus.number, round(bus.start / fps, 3), round(bus.end / fps, 3),
                directional_by_bus[bus.number]["toward_bus"], directional_by_bus[bus.number]["away_from_bus"])
               for bus in buses))
    write_csv(output / "bus_directions_1min.csv",
              ("minute_from_video_start", "start_seconds", "end_seconds", "toward_bus", "away_from_bus"),
              ((minute + 1, minute * 60, round(min((minute + 1) * 60, frames / fps), 3),
                directional_by_minute[minute]["toward_bus"],
                directional_by_minute[minute]["away_from_bus"])
               for minute in range(math.ceil(frames / fps / 60))))
    write_csv(output / "passenger_events.csv",
              ("event", "person_id", "frame", "seconds", "bus_id", "evidence", "source_track_id", "foot_x", "foot_y"),
              ((event.kind, event.person, event.frame, round(event.frame / fps, 3), event.bus or "",
                event.evidence, event.detection.source_id, *(round(value, 1) for value in event.detection.foot))
               for event in events))
    write_csv(output / "waiting_at_interval_end.csv", ("interval_start", "frame", "seconds", "person_id"),
              ((key, observed[-1], round(observed[-1] / fps, 3), person)
               for key, observed in bins.items() for person in sorted(snapshots[key])))
    write_csv(output / "bus_stops.csv",
              ("bus_id", "start_frame", "end_frame", "last_seen_frame", "start_seconds", "end_seconds",
               "departure_check_available", "x1", "y1", "x2", "y2"),
              ((bus.number, bus.start, bus.end, bus.last_seen, round(bus.start / fps, 3), round(bus.end / fps, 3),
                frames - 1 - bus.last_seen >= 4 * fps, bus.box.x1, bus.box.y1, bus.box.x2, bus.box.y2)
               for bus in buses))
    write_csv(output / "group_movements.csv",
              ("start_seconds", "end_seconds", "direction", "observed_tracks", "person_ids", "status", "bus_ids"),
              ((round(move.crossings[0][1].frame / fps, 3), round(move.crossings[-1][1].frame / fps, 3),
                move.gate, len({person for person, _ in move.crossings}),
                ",".join(str(person) for person, _ in move.crossings),
                "possible_boarding_review" if move.nearby_buses else "destination_unverified",
                ",".join(map(str, move.nearby_buses))) for move in movements or ()))
    wait = next(reversed(snapshots.values()))
    unique = wait.union(*(overall[kind] for kind in STOP_EVENTS))
    summary = {
        "video": report.get("video"), "camera": camera, "frames": frames, "fps_out": fps,
        "bus_detection_frames": len(detections), "bus_stops": len(buses),
        "appearance": args.appearance if links is not None else None,
        "appearance_links": sum(link["stage"] == "appearance" and link["status"] == "merged" for link in links or ()),
        "waiting_at_end": len(wait), "smoothed_occupancy_at_end": time_series[-1],
        "mean_waiting": round(sum(time_series) / frames, 3),
        "smoothed_peak_waiting": max(time_series),
        "groups_toward_edge": None if movements is None else len(movements),
        "toward_bus": sum(move.direction == "toward_bus" for move in bus_movements),
        "away_from_bus": sum(move.direction == "away_from_bus" for move in bus_movements),
        **{kind: len(overall[kind]) for kind in KINDS}, "unique_people_in_four_categories": len(unique),
    }
    write_json(output / "passengers_summary.json", summary)
    return summary


def compare_fragments(first, second, fps):
    a, b = first.last, second.first
    return (0 < b.frame - a.frame <= 20 * fps
            and math.dist(a.box.foot, b.box.foot) <= 0.85 * (a.box.height + b.box.height) / 2)


def run(args):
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
    def scale(poly):
        return [(x * width / ref_w, y * height / ref_h) for x, y in poly]

    settings["exclusion_areas"] = [scale(poly) for poly in config.get("exclusion_areas", ())]
    bus_zone = scale(polygon(config["bus_service_area"], ref_w, ref_h)) if "bus_service_area" in config else []
    exit_areas = [scale(polygon(area, ref_w, ref_h)) for area in config.get("pedestrian_exit_areas", ())]
    boarding_areas = []
    for area in config.get("boarding_areas", ()):
        positions = area.get("bus_foot_area") if isinstance(area, dict) else None
        points = area["points"] if isinstance(area, dict) else area
        boarding_areas.append(BoardingArea(
            scale(polygon(points, ref_w, ref_h)),
            scale(polygon(positions, ref_w, ref_h)) if positions else None,
        ))
    gates = {}
    for name, endpoints in config.get("group_exit_gates", {}).items():
        if (len(endpoints) != 2 or any(len(point) != 2 for point in endpoints)
                or endpoints[0] == endpoints[1]
                or any(not 0 <= x <= ref_w or not 0 <= y <= ref_h for x, y in endpoints)):
            raise ValueError(f"group exit gate {name!r} must have two distinct points within the reference image")
        gates[name] = scale(endpoints)
    bus_detections = read_buses(args.detections, frames)
    buses = bus_stops(bus_detections, fps, settings["waiting_area"], bus_zone, height, args.min_bus_stop)
    lookup, vectors = (load_features(args.embeddings, args.appearance) if args.embeddings
                       else ({}, np.empty((0, 0), dtype=np.float32)))
    people = read_detections(args.detections, settings, frames, width, height)
    histories, _, _ = build_tracklets(people, settings, lookup, vectors, frames, fps, 1.2, keep_outside=True)
    groups = {}
    raw = [0] * frames
    for key, observations in histories.items():
        for obs in observations:
            raw[obs.frame] += int(obs.waiting)
        groups[key] = Group({key}, observations, {obs.frame for obs in observations})
        update_gallery(groups[key], vectors)
    links = []
    stitch_motion(groups, vectors, fps, 3.0, links)
    stitch_motion(groups, vectors, fps, 12.0, links, stationary=True)
    if lookup:
        stitch_appearance(groups, vectors, args, fps, links,
                          compatible=lambda first, second: compare_fragments(first, second, fps))
    events = passenger_events(groups, buses, settings["waiting_area"], exit_areas,
                              (width, height), fps, frames, args.min_wait, boarding_areas)
    movements = group_movements(groups, gates, buses, settings["waiting_area"], fps) if gates else None
    bus_movements = directional_bus_movements(groups, buses, fps)
    stamp = re.search(r"(\d{2}\.\d{2}\.\d{4}_\d{2}\.\d{2}\.\d{2})", video)
    start = args.start or (datetime.strptime(stamp[1], "%d.%m.%Y_%H.%M.%S") if stamp else None)
    return save_results(args, report, groups, bus_detections, buses, events,
                        movements, bus_movements, raw, fps, start, links if lookup else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("detections", "report", "zones", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--embeddings", type=Path, help="existing embeddings.npz with clean HSV and DINOv2 features")
    parser.add_argument("--appearance", choices=("dino", "combined", "hsv"), default="dino")
    parser.add_argument("--start", type=datetime.fromisoformat, help="start timestamp for clock-aligned bins")
    parser.add_argument("--min-bus-stop", type=float, default=2.5, help="stable bus presence in seconds")
    parser.add_argument("--min-wait", type=float, default=5.0, help="minimum waiting before a departure")
    parser.set_defaults(min_fragment=0.8, similarity=0.80, margin=0.055)
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.min_wait, args.min_bus_stop)):
        parser.error("time thresholds must be finite and positive")
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
