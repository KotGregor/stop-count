#!/usr/bin/env python3
"""Estimate unique people waiting at a stop within one video, from saved detections."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from botreid_stop_zones import resolve_zone_config
from convert_zones import read_json, write_json
from stop_count import Detection, Track, contains, deduplicate, load_settings, match_cost, minimum_cost_assignment, read_detections


@dataclass(frozen=True)
class Observation:
    frame: int
    box: Detection
    waiting: bool
    feature: int | None
    approach: str = ""


@dataclass
class Group:
    ids: set[int]
    observations: list[Observation]
    frames: set[int]
    gallery: np.ndarray | None = None
    recovered_entries: dict[int, str] = field(default_factory=dict)

    @property
    def first(self):
        return self.observations[0]

    @property
    def last(self):
        return self.observations[-1]


@dataclass
class Visit:
    observations: list[Observation]
    approach: str = ""
    end: str = "lost"
    status: str = "unverified_inside"
    confirmed_frame: int | None = None
    entry_method: str = ""


@dataclass(frozen=True)
class Display:
    label: str
    state: str
    box: Detection
    counted: bool = False
    qualified: bool = False


def load_features(path, representation):
    with np.load(path, allow_pickle=False) as archive:
        vectors = archive["vec"].astype(np.float32)
        frames, ids, clean = (archive[key] for key in ("frame", "tid", "clean"))
        if any(values.shape != (len(vectors),) for values in (frames, ids, clean)):
            raise ValueError("embeddings.npz arrays are not aligned")
        if not vectors.size:
            return {}, np.empty((0, 0), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != 1920:
            raise ValueError("expected HSV + DINOv2-base vectors (1920 values), saved with --dump-emb")
        hsv, dino = vectors[:, :384], vectors[:, 384:]
        valid = np.asarray(clean, dtype=bool) & np.isfinite(vectors).all(axis=1)
        for part in (hsv, dino):
            lengths = np.linalg.norm(part, axis=1)
            valid &= lengths > 0
            part /= np.maximum(lengths[:, None], 1e-9)
        if representation == "combined":
            vectors /= np.float32(math.sqrt(2))
        else:
            vectors = hsv if representation == "hsv" else dino
        lookup = {(int(frame), str(track)): index for index, (frame, track) in enumerate(zip(frames, ids)) if valid[index]}
        return lookup, vectors


def in_exclusion(box, exclusions):
    sides = (
        (box.x, box.y1), (box.x, box.y2),
        (box.x1, (box.y1 + box.y2) / 2), (box.x2, (box.y1 + box.y2) / 2),
    )
    return any(all(contains(poly, point) for point in sides) for poly in exclusions)


def build_tracklets(detections, settings, features, vectors, frame_count, fps, local_gap, *, keep_outside=False):
    histories = defaultdict(list)
    active, latest_feature = [], {}
    next_id, removed = 1, 0
    waiting = settings["waiting_area"]
    exclusions = settings["exclusion_areas"]
    rejected = defaultdict(list)
    for frame in range(frame_count):
        candidates = {}
        for box in detections.get(frame, ()):
            inside = contains(waiting, box.foot)
            approach = "" if inside else next(
                (name for name, area in settings["approaches"].items() if contains(area, box.foot)), ""
            )
            if in_exclusion(box, exclusions):
                rejected[frame].append(Display("ad", "rejected", box))
            elif inside or approach or keep_outside:
                candidates[box] = (inside, approach)
            else:
                rejected[frame].append(Display("outside", "rejected", box))
        kept = deduplicate(candidates)
        removed += len(candidates) - len(kept)
        for box in candidates.keys() - set(kept):
            rejected[frame].append(Display("duplicate", "rejected", box))
        observations = [
            Observation(frame, box, candidates[box][0], features.get((frame, box.source_id)), candidates[box][1])
            for box in kept
        ]
        active = [track for track in active if (frame - track.observations[-1][0]) / fps <= local_gap]
        matches = local_matches(active, observations, vectors, latest_feature, frame, fps)
        for i, observation in enumerate(observations):
            track = matches.get(i)
            if track is None:
                track = Track(next_id)
                active.append(track)
                next_id += 1
            track.observations.append((frame, observation.box))
            histories[track.number].append(observation)
            if observation.feature is not None:
                latest_feature[track.number] = (frame, observation.feature)
    return histories, removed, rejected


def local_matches(active, observations, vectors, latest_feature, frame, fps):
    if not active or not observations:
        return {}
    unmatched = 0.62
    costs = []
    for track in active:
        last = latest_feature.get(track.number)
        row = []
        for observation in observations:
            cost = match_cost(track, frame, observation.box, fps)
            # Appearance can resolve close alternatives. It cannot rescue an implausible jump.
            if 0.16 <= cost < unmatched and last is not None and observation.feature is not None and (frame - last[0]) / fps <= 2:
                similarity = float(vectors[last[1]] @ vectors[observation.feature])
                cost += 0.12 * (0.65 - similarity)
            row.append(min(cost, 2 * unmatched) if cost < unmatched else 2 * unmatched)
        costs.append(row + [unmatched] * len(active))
    assignment = minimum_cost_assignment(costs)
    return {column: track for track, column in zip(active, assignment) if column < len(observations)}


def update_gallery(group, vectors):
    indices = list(dict.fromkeys(obs.feature for obs in group.observations if obs.feature is not None))
    if len(indices) > 16:
        indices = [indices[i] for i in np.linspace(0, len(indices) - 1, 16, dtype=int)]
    group.gallery = vectors[indices] if indices else None


def merge(groups, first, second, vectors):
    a, b = groups[first], groups[second]
    if a.frames & b.frames:
        raise ValueError("cannot merge simultaneous observations")
    a.ids.update(b.ids)
    a.frames.update(b.frames)
    a.recovered_entries.update(b.recovered_entries)
    a.observations = sorted(a.observations + b.observations, key=lambda item: item.frame)
    update_gallery(a, vectors)
    del groups[second]


def temporal_order(a, b):
    if a.last.frame < b.first.frame:
        return a, b
    if b.last.frame < a.first.frame:
        return b, a
    return None


def transitions(a, b):
    order = temporal_order(a, b)
    if order:
        first, second = order
        return [(first.last, second.first)]
    if a.frames & b.frames:
        return []
    sequence = sorted([(obs.frame, 0, obs) for obs in a.observations]
                      + [(obs.frame, 1, obs) for obs in b.observations])
    return [(left[2], right[2]) for left, right in zip(sequence, sequence[1:]) if left[1] != right[1]]


def position_cost(first, second, fps, short_gap):
    gap = (second.frame - first.frame) / fps
    if gap > short_gap:
        return math.inf
    left, right = first.box, second.box
    height = (left.height + right.height) / 2
    top = math.hypot(left.x - right.x, left.y1 - right.y1) / height
    foot = math.dist(left.foot, right.foot) / height
    if top > 0.30 or foot > 0.45:
        return math.inf
    return 0.65 * top + 0.35 * foot + 0.05 * gap


def stable_endpoint(group, tail, fps):
    edge = group.last.frame if tail else group.first.frame
    nearby = [obs.box for obs in group.observations if obs.waiting and abs(obs.frame - edge) <= 2 * fps]
    if len(nearby) < 2:
        return None
    points = np.array([(box.x, box.y1, box.y2, box.height) for box in nearby])
    center = np.median(points, axis=0)
    spread = np.max(np.hypot(points[:, 0] - center[0], points[:, 2] - center[2])) / center[3]
    return center if spread <= 0.18 else None


def stationary_cost(first, second, gap):
    if first is None or second is None:
        return math.inf
    height = (first[3] + second[3]) / 2
    head = math.hypot(first[0] - second[0], first[1] - second[1]) / height
    foot = math.hypot(first[0] - second[0], first[2] - second[2]) / height
    if head > 0.20 or foot > 0.22:
        return math.inf
    return 0.60 * head + 0.40 * foot + 0.008 * gap


def add_link(links, stage, a, b, fps, score, margin, status, boundary=None):
    if boundary is None:
        boundary = min(transitions(a, b), key=lambda pair: pair[1].frame - pair[0].frame)
    left, right = boundary
    left_group, right_group = (a, b) if left.frame in a.frames else (b, a)
    links.append({
        "stage": stage, "left_tracklet": min(left_group.ids), "right_tracklet": min(right_group.ids),
        "left_frame": left.frame, "right_frame": right.frame,
        "left_seconds": round(left.frame / fps, 3), "right_seconds": round(right.frame / fps, 3),
        "gap_seconds": round((right.frame - left.frame) / fps, 3),
        "score": round(score, 4), "margin": round(margin, 4) if margin is not None else "", "status": status,
    })


def stitch_motion(groups, vectors, fps, gap_limit, links, *, stationary=False):
    # A fragment can have a previous and a next fragment. Compare alternatives in each direction.
    while True:
        by_start = sorted(groups, key=lambda key: groups[key].first.frame)
        outgoing, incoming, boundaries = defaultdict(list), defaultdict(list), {}
        endpoints = {
            key: (stable_endpoint(group, False, fps), stable_endpoint(group, True, fps))
            for key, group in groups.items()
        } if stationary else {}
        for index, first in enumerate(by_start):
            a = groups[first]
            for second in by_start[index + 1:]:
                b = groups[second]
                gap = (b.first.frame - a.last.frame) / fps
                if gap > gap_limit:
                    break
                if stationary:
                    if gap <= 0:
                        continue
                    cost = stationary_cost(endpoints[first][1], endpoints[second][0], gap)
                    boundary = (a.last, b.first)
                else:
                    pairs = transitions(a, b)
                    if not pairs:
                        continue
                    scored = sorted((position_cost(left, right, fps, gap_limit), left.frame, left, right)
                                    for left, right in pairs)
                    # Interleaving requires evidence at two switches, not just one close pair.
                    cost = scored[1 if len(scored) > 1 else 0][0]
                    boundary = scored[0][2:]
                if cost <= (0.24 if stationary else 0.37):
                    boundaries[first, second] = boundary
                    outgoing[first].append((cost, second))
                    incoming[second].append((cost, first))
        for choices in (*outgoing.values(), *incoming.values()):
            choices.sort()
        candidates = []
        for first, choices in outgoing.items():
            cost, second = choices[0]
            reverse = incoming[second]
            margin = min(choices[1][0] - cost if len(choices) > 1 else math.inf,
                         reverse[1][0] - cost if len(reverse) > 1 else math.inf)
            if reverse[0][1] == first and margin >= (0.075 if stationary else 0.055):
                candidates.append((cost, first, second, margin))
        if not candidates:
            return
        used = set()
        for cost, first, second, margin in sorted(candidates):
            if first in used or second in used:
                continue
            add_link(links, "stationary" if stationary else "motion", groups[first], groups[second], fps, cost,
                     margin if math.isfinite(margin) else None, "merged", boundaries[first, second])
            merge(groups, first, second, vectors)
            used.update((first, second))


def appearance_score(a, b):
    matrix = np.clip(a @ b.T, -1, 1)
    return min(float(np.median(matrix.max(axis=0))), float(np.median(matrix.max(axis=1))))


def competing_margin(choices, groups):
    score, winner = choices[0]
    winner_frames = groups[winner].frames
    return next((score - other_score for other_score, other in choices[1:]
                 if winner_frames & groups[other].frames), math.inf)


def stitch_appearance(groups, vectors, args, fps, links, *, compatible=None):
    # Recompute the full group's gallery after a merge, so a single similar frame
    # cannot pull a sequence of different people into the same identity.
    while True:
        eligible = [key for key, g in groups.items() if g.gallery is not None and len(g.gallery) >= 3
                    and len(g.observations) >= max(2, math.ceil(args.min_fragment * fps))]
        outgoing, incoming = defaultdict(list), defaultdict(list)
        for i, j in combinations(eligible, 2):
            a, b = groups[i], groups[j]
            if a.frames & b.frames:
                continue
            first, second = (i, j) if a.first.frame < b.first.frame else (j, i)
            if compatible is not None and not compatible(groups[first], groups[second]):
                continue
            score = appearance_score(a.gallery, b.gallery)
            outgoing[first].append((score, second))
            incoming[second].append((score, first))
        for choices in (*outgoing.values(), *incoming.values()):
            choices.sort(key=lambda item: (-item[0], item[1]))
        candidates = []
        for first, choices in outgoing.items():
            score, second = choices[0]
            reverse = incoming[second]
            margin = min(competing_margin(choices, groups), competing_margin(reverse, groups))
            if reverse[0][1] == first and score >= args.similarity and margin >= args.margin:
                candidates.append((score, first, second, margin))
        if not candidates:
            for first, choices in outgoing.items():
                score, second = choices[0]
                if score >= args.similarity - 0.08:
                    margin = score - choices[1][0] if len(choices) > 1 else None
                    add_link(links, "appearance", groups[first], groups[second], fps, score, margin, "review")
            return
        used = set()
        for score, first, second, margin in sorted(candidates, key=lambda item: -item[0]):
            if first in used or second in used:
                continue
            add_link(links, "appearance", groups[first], groups[second], fps, score,
                     margin if math.isfinite(margin) else None, "merged")
            merge(groups, first, second, vectors)
            used.update((first, second))


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(columns)
        writer.writerows(rows)


def approach_evidence(previous, current, settings, fps):
    max_gap = settings["gap_seconds"] * fps
    if not previous or current.frame - previous[-1].frame > max_gap:
        return ""
    name = previous[-1].approach
    recent = [obs for obs in previous if current.frame - obs.frame <= 8 * fps]
    if len(recent) < max(2, math.ceil(0.30 * fps)):
        return ""
    distance = math.dist(recent[0].box.foot, current.box.foot) / current.box.height
    return name if distance >= 0.30 else ""


def boundary_distance(point, polygon):
    x, y = point
    closest = math.inf
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if not length2:
            continue
        u = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length2))
        closest = min(closest, math.hypot(x - ax - u * dx, y - ay - u * dy))
    return closest


def trailing_approach(observations, frame, fps, gap):
    tail = []
    last = frame
    for obs in reversed(observations):
        if obs.frame >= frame:
            continue
        if not obs.approach or last - obs.frame > gap * fps or frame - obs.frame > 8 * fps:
            break
        if tail and tail[-1].approach != obs.approach:
            break
        tail.append(obs)
        last = obs.frame
    return list(reversed(tail))


def recovered_approach(before, after, settings, fps, *, allow_sparse):
    if not before or len(after) < 2:
        return ""
    sparse = len(before) == 1
    if sparse and (not allow_sparse or fps > 2 or after[0].frame - before[0].frame > 1.5 * fps):
        return ""
    if not sparse and len(before) < max(2, math.ceil(0.30 * fps)):
        return ""
    first = before[0].box
    for obs in after[1:]:
        if obs.frame - after[0].frame > 3 * fps:
            break
        height = (obs.box.height + first.height) / 2
        depth = boundary_distance(obs.box.foot, settings["waiting_area"]) / height
        progress = math.dist(first.foot, obs.box.foot) / height
        if depth >= (0.12 if sparse else 0.07) and progress >= (0.45 if sparse else 0.30):
            return before[-1].approach
    return ""


def edge_gallery(observations, vectors, frame, fps):
    ids = [obs.feature for obs in observations if obs.feature is not None and abs(obs.frame - frame) <= 6 * fps]
    if len(ids) >= 2:
        positions = np.linspace(0, len(ids) - 1, min(len(ids), 8), dtype=int)
        return vectors[[ids[i] for i in positions]]
    return None


def backtrack_cost(source, target, vectors, fps, args):
    before, after = source.last, target.first
    gap = (after.frame - before.frame) / fps
    if not 0 < gap <= args.backtrack_gap:
        return None
    left, right = before.box, after.box
    height = (left.height + right.height) / 2
    head = math.hypot(left.x - right.x, left.y1 - right.y1) / height
    foot = math.dist(left.foot, right.foot) / height
    limit = (0.36 if before.waiting else 0.50) + 0.055 * gap
    if max(head, foot) > limit:
        return None
    geometry = 0.60 * head + 0.40 * foot
    a = edge_gallery(source.observations, vectors, before.frame, fps)
    b = edge_gallery(target.observations, vectors, after.frame, fps)
    similarity = appearance_score(a, b) if a is not None and b is not None else None
    if similarity is None:
        if gap > 1.5 or geometry > 0.24:
            return None
        return geometry + 0.055 * gap + 0.08, None
    if similarity < (args.similarity - 0.035 if gap > 2.5 else args.similarity - 0.12):
        return None
    return geometry + 0.055 * gap + 0.32 * (1 - similarity), similarity


def backward_pass(groups, vectors, settings, args, fps, last_frame, links):
    # Recover entrance evidence already present across adjoining observations first.
    for group in groups.values():
        for visit in find_visits(group, settings, args, fps, last_frame):
            if visit.status != "unverified_inside":
                continue
            start = visit.observations[0].frame
            previous = trailing_approach(group.observations, start, fps, settings["gap_seconds"])
            name = recovered_approach(previous, visit.observations, settings, fps, allow_sparse=True)
            if name:
                group.recovered_entries[start] = name

    reviewed = set()
    while True:
        visits_by_group = {key: find_visits(g, settings, args, fps, last_frame) for key, g in groups.items()}
        by_target, by_source = defaultdict(list), defaultdict(list)
        for target_id, target in groups.items():
            visits = visits_by_group[target_id]
            if not visits or visits[0].status != "unverified_inside":
                continue
            visit = visits[0]
            start = visit.observations[0].frame
            if start != target.first.frame:
                continue
            for source_id, source in groups.items():
                if source_id == target_id or source.last.frame >= start:
                    continue
                candidate = backtrack_cost(source, target, vectors, fps, args)
                if candidate is None:
                    continue
                cost, similarity = candidate
                if source.last.waiting:
                    source_visits = visits_by_group[source_id]
                    if not source_visits or source_visits[-1].status == "short_inside" or source_visits[-1].end == "observed_exit":
                        continue
                    if source.last.frame - source_visits[-1].observations[-1].frame > 0:
                        continue
                    name = ""
                else:
                    previous = trailing_approach(source.observations, start, fps, args.backtrack_gap)
                    name = recovered_approach(previous, visit.observations, settings, fps, allow_sparse=False)
                    if not name:
                        continue
                by_target[target_id].append((cost, source_id, name, similarity))
                by_source[source_id].append((cost, target_id))
        for options in (*by_target.values(), *by_source.values()):
            options.sort(key=lambda option: (option[0], option[1]))
        accepted = []
        for target_id, options in by_target.items():
            cost, source_id, name, similarity = options[0]
            others = by_source[source_id]
            margin = min(options[1][0] - cost if len(options) > 1 else math.inf,
                         others[1][0] - cost if len(others) > 1 else math.inf)
            if others[0][1] == target_id and cost <= 0.54 and margin >= 0.07:
                accepted.append((cost, source_id, target_id, name, similarity, margin))
            elif cost <= 0.54 and (source_id, target_id) not in reviewed:
                stage = "backward_approach" if name else "backward_inside"
                add_link(links, stage, groups[source_id], groups[target_id], fps, cost,
                         margin if math.isfinite(margin) else None, "review")
                links[-1]["appearance_similarity"] = round(similarity, 4) if similarity is not None else ""
                reviewed.add((source_id, target_id))
        if not accepted:
            break
        used = set()
        for cost, source_id, target_id, name, similarity, margin in sorted(accepted):
            if source_id in used or target_id in used:
                continue
            source, target = groups[source_id], groups[target_id]
            if name:
                target.recovered_entries[target.first.frame] = name
            add_link(links, "backward_approach" if name else "backward_inside",
                     source, target, fps, cost, margin if math.isfinite(margin) else None, "merged")
            links[-1]["appearance_similarity"] = round(similarity, 4) if similarity is not None else ""
            merge(groups, source_id, target_id, vectors)
            used.update((source_id, target_id))


def find_visits(group, settings, args, fps, last_frame):
    visits = []
    current, outside, previous = None, [], None
    for observation in group.observations:
        if previous is not None and observation.frame - previous.frame > args.visit_gap * fps:
            current, outside = None, []
        previous = observation
        if observation.waiting:
            if current is None:
                direct = approach_evidence(outside, observation, settings, fps)
                recovered = group.recovered_entries.get(observation.frame, "")
                current = Visit([], recovered or direct, entry_method="backtracked" if recovered else "observed" if direct else "")
                visits.append(current)
            current.observations.append(observation)
            outside = []
            continue
        if outside and (outside[-1].approach != observation.approach
                        or observation.frame - outside[-1].frame > settings["gap_seconds"] * fps):
            outside = []
        outside.append(observation)
        if current is not None and len(outside) >= max(3, math.ceil(1.0 * fps)) and observation.frame - outside[0].frame >= 2 * fps:
            edge = current.observations[-1]
            moved = math.dist(edge.box.foot, observation.box.foot) / edge.box.height
            if moved >= 0.35:
                current.end = "observed_exit"
                current = None
    if current is not None and last_frame - current.observations[-1].frame <= args.hold_gap * fps:
        current.end = "video_end"

    has_known_origin = False
    for visit in visits:
        start = visit.observations[0].frame
        required = max(1, math.ceil(args.min_wait * fps))
        if len(visit.observations) < required:
            visit.status = "short_inside"
            continue
        confirmed = visit.observations[required - 1].frame
        within_window = confirmed - start <= settings["confirmation_window_seconds"] * fps
        early = sum(obs.frame <= (args.initial_window + 1) * fps for obs in visit.observations)
        if visit.approach and within_window:
            visit.status = "return" if has_known_origin else "arrival"
        elif not has_known_origin and start <= args.initial_window * fps and early >= max(2, math.ceil(0.30 * fps)):
            visit.status = "initial"
        else:
            visit.status = "unverified_inside"
            continue
        visit.confirmed_frame = confirmed
        has_known_origin = True
    return visits


def add_hold_frames(holds, label, visit, occupied, fps, hold_gap):
    for before, after in zip(visit.observations, visit.observations[1:]):
        gap = after.frame - before.frame
        if gap < 2 or gap / fps > hold_gap or position_cost(before, after, fps, hold_gap) > 0.30:
            continue
        for frame in range(before.frame + 1, after.frame):
            if frame not in occupied:
                holds[frame].append(Display(label, "temporarily_hidden", before.box, qualified=True))


def finish_occupancy(output, observations, holds, total, fps):
    rows = []
    for frame in range(total):
        visible = [item for item in observations.get(frame, ()) if item.state != "approach"]
        waiting = sum(item.qualified for item in visible)
        hidden = []
        for item in holds.get(frame, ()):
            # A nearby unresolved box can be the same person during a fragment switch.
            if any(math.dist(item.box.foot, other.box.foot) < 0.35 * min(item.box.height, other.box.height)
                   for other in visible + hidden):
                continue
            hidden.append(item)
        if hidden:
            observations[frame].extend(hidden)
        rows.append((frame, round(frame / fps, 3), len(visible), waiting, len(hidden), waiting + len(hidden)))
    write_csv(output / "continuity_occupancy.csv",
              ("frame", "seconds", "visible_in_zone", "visible_waiting", "temporarily_hidden", "estimated_waiting"), rows)
    return max((row[-1] for row in rows), default=0)


LINK_FIELDS = (
    "stage", "left_person_id", "right_person_id", "left_tracklet", "right_tracklet", "left_frame", "right_frame",
    "left_seconds", "right_seconds", "gap_seconds", "score", "appearance_similarity", "margin", "status",
)


def distinct_waiter_evidence(frames, observations, fps):
    confirmed, seen = set(), set()
    together = Counter()
    for frame in frames:
        visible = {item.label for item in observations.get(frame, ())
                   if item.qualified and item.state not in {"approach", "temporarily_hidden"}}
        seen.update(visible)
        confirmed.update(label for label in visible if label.startswith("P"))
        together.update(combinations(sorted(visible), 2))
    graph = {label: set() for label in seen}
    # Independent origins or repeated simultaneous observations distinguish a pair.
    for a, b in combinations(confirmed, 2):
        graph[a].add(b)
        graph[b].add(a)
    for (a, b), hits in together.items():
        if hits >= max(2, math.ceil(fps)):
            graph[a].add(b)
            graph[b].add(a)
    best = confirmed.copy()
    for first in sorted(seen):
        distinct = {first}
        candidates = graph[first].copy()
        while candidates:
            chosen = max(sorted(candidates), key=lambda label: len(graph[label] & candidates))
            distinct.add(chosen)
            candidates.intersection_update(graph[chosen])
        if len(distinct) > len(best):
            best = distinct
    return best, confirmed


def write_results(output, groups, links, tracklet_count, removed, report, fps, args, settings):
    output.mkdir(parents=True, exist_ok=True)
    people, visits_rows, person_by_tracklet = [], [], {}
    observations, holds = defaultdict(list), defaultdict(list)
    numbering, origins = Counter(), Counter()
    recovered_visits = 0
    total = int(report["frames"])
    for group in sorted(groups.values(), key=lambda item: (item.first.frame, min(item.ids))):
        waiting_frames = sum(obs.waiting for obs in group.observations)
        visits = find_visits(group, settings, args, fps, total - 1)
        counted = any(visit.status in {"initial", "arrival", "return"} for visit in visits)
        unresolved = any(visit.status == "unverified_inside" for visit in visits)
        prefix = "P" if counted else "U" if unresolved else "T"
        numbering[prefix] += 1
        label = f"{prefix}{numbering[prefix]:03d}"
        person_by_tracklet.update(dict.fromkeys(group.ids, label))
        samples = sum(obs.feature is not None for obs in group.observations)
        status = "counted" if counted else "unverified_inside" if unresolved else "short_or_outside"
        people.append((label, status, group.first.frame, group.last.frame, round(group.first.frame / fps, 3),
                       round(group.last.frame / fps, 3), round(waiting_frames / fps, 3), samples,
                       ",".join(map(str, sorted(group.ids)))))
        for obs in group.observations:
            if not obs.waiting:
                observations[obs.frame].append(Display(label, "approach", obs.box, counted))
        for visit in visits:
            origins[visit.status] += 1
            if visit.status in {"arrival", "return"} and visit.entry_method == "backtracked":
                recovered_visits += 1
            qualified = visit.status != "short_inside"
            state = "waiting" if visit.status in {"initial", "arrival", "return"} else visit.status
            begin, end = visit.observations[0].frame, visit.observations[-1].frame
            visits_rows.append((label, visit.status, visit.approach, begin, end, round(begin / fps, 3),
                                round(end / fps, 3), visit.confirmed_frame if visit.confirmed_frame is not None else "",
                                round(len(visit.observations) / fps, 3), visit.end, visit.entry_method))
            for obs in visit.observations:
                observations[obs.frame].append(Display(label, state, obs.box, counted, qualified))
            if qualified:
                add_hold_frames(holds, label, visit, group.frames, fps, args.hold_gap)
    peak = finish_occupancy(output, observations, holds, total, fps)
    from stop_timeline import interval_key
    stamp = re.search(r"(\d{2}\.\d{2}\.\d{4}_\d{2}\.\d{2}\.\d{2})", report.get("video") or "")
    start = args.start or (datetime.strptime(stamp[1], "%d.%m.%Y_%H.%M.%S") if stamp else None)
    frames_by_interval = defaultdict(list)
    for frame in range(total):
        key = interval_key(frame, fps, start)
        frames_by_interval[key].append(frame)
    interval_rows = []
    for key, frames in frames_by_interval.items():
        distinct, confirmed = distinct_waiter_evidence(frames, observations, fps)
        interval_rows.append((key, round(len(frames) / fps, 3), len(distinct), ",".join(sorted(distinct)),
                              len(confirmed)))
    write_csv(output / "unique_waiters_15min.csv",
              ("interval_start", "observed_seconds", "unique_waiters", "person_ids", "origin_confirmed_waiters"),
              interval_rows)
    write_csv(output / "people.csv",
              ("person_id", "status", "first_frame", "last_frame", "first_seconds", "last_seconds",
               "observed_waiting_seconds", "clean_embeddings", "tracklets"), people)
    write_csv(output / "presence_visits.csv",
              ("person_id", "origin", "approach", "first_frame", "last_frame", "first_seconds", "last_seconds",
               "confirmed_frame", "observed_waiting_seconds", "end_reason", "entry_method"),
              sorted(visits_rows, key=lambda row: (row[3], row[0])))
    write_csv(output / "observations.csv",
              ("frame", "seconds", "person_id", "counted", "waiting_area", "source_id", "x1", "y1", "x2", "y2", "confidence", "state"),
              ((frame, round(frame / fps, 3), item.label, int(item.counted), int(item.state != "approach"),
                item.box.source_id, round(item.box.x1, 2), round(item.box.y1, 2), round(item.box.x2, 2),
                round(item.box.y2, 2), round(item.box.confidence, 4), item.state)
               for frame, entries in sorted(observations.items()) for item in entries if item.state != "temporarily_hidden"))
    for link in links:
        for side in ("left", "right"):
            link[f"{side}_person_id"] = person_by_tracklet[link[f"{side}_tracklet"]]
    write_csv(output / "unique_links.csv", LINK_FIELDS, ((link.get(field, "") for field in LINK_FIELDS) for link in links))
    distinct, confirmed = distinct_waiter_evidence(range(total), observations, fps)
    summary = {
        "video": report.get("video"),
        "fps_out": fps,
        "unique_people_estimate": len(distinct),
        "distinct_waiter_evidence_ids": sorted(distinct),
        "origin_confirmed_waiters": len(confirmed),
        "initial_people": origins["initial"],
        "new_arrivals": origins["arrival"],
        "return_visits": origins["return"],
        "backtracked_entry_visits": recovered_visits,
        "backtracked_links": sum(link["stage"].startswith("backward_") and link["status"] == "merged" for link in links),
        "unverified_waiting_groups": numbering["U"],
        "unverified_waiting_visits": origins["unverified_inside"],
        "peak_estimated_waiting": peak,
        "counted_with_fewer_than_3_clean_embeddings": sum(row[1] == "counted" and row[7] < 3 for row in people),
        "unconfirmed_short_or_outside_groups": sum(row[1] == "short_or_outside" for row in people),
        "review_pairs": sum(link["status"] == "review" for link in links),
        "motion_links": sum(link["stage"] == "motion" for link in links),
        "stationary_links": sum(link["stage"] == "stationary" for link in links),
        "appearance_links": sum(link["stage"] == "appearance" and link["status"] == "merged" for link in links),
        "local_tracklets": tracklet_count,
        "duplicate_boxes_removed": removed,
        "appearance": args.appearance,
        "similarity_threshold": args.similarity,
        "similarity_margin": args.margin,
        "min_observed_waiting_seconds": args.min_wait,
    }
    write_json(output / "unique_summary.json", summary)
    return summary, observations


def preview(video, output, observations, rejected, report, fps):
    import cv2

    width, height, step = int(report["width"]), int(report["height"]), int(report["step"])
    if step <= 0:
        raise ValueError("report step must be positive")
    colors = {
        "waiting": (105, 224, 78), "approach": (252, 173, 61),
        "unverified_inside": (38, 218, 252), "short_inside": (108, 183, 222),
        "temporarily_hidden": (228, 224, 135), "rejected": (168, 168, 168),
    }
    capture = cv2.VideoCapture(str(video))
    target = output / "unique_preview.mp4"
    work = output / "unique_preview.part.mp4"
    writer = None
    successful = False
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open {video}")
        writer = cv2.VideoWriter(str(work), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise ValueError(f"could not write {target}")
        for frame in range(int(report["frames"])):
            if frame and any(not capture.grab() for _ in range(step - 1)):
                raise ValueError(f"{video.name}: could not seek to sampled frame {frame}")
            ok, image = capture.read()
            if not ok or image.shape[:2] != (height, width):
                raise ValueError(f"{video.name}: frame {frame} does not match report.json")
            for item in [*rejected.get(frame, ()), *observations.get(frame, ())]:
                box = item.box
                color = colors[item.state]
                start, end = (round(box.x1), round(box.y1)), (round(box.x2), round(box.y2))
                cv2.rectangle(image, start, end, color, 1 if item.state == "rejected" else 2)
                suffix = {"temporarily_hidden": " lost", "unverified_inside": " ?", "short_inside": " ?"}.get(item.state, "")
                label = item.label + suffix
                anchor = (start[0] + 4, max(start[1] + 23, 26))
                cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            cv2.putText(image, f"{frame / fps:.2f}s  frame {frame}", (22, 34), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(image)
        successful = True
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not successful:
            work.unlink(missing_ok=True)
    work.replace(target)


def run(args):
    report = read_json(args.report)
    width, height, frames = (int(report[field]) for field in ("width", "height", "frames"))
    fps = float(report["fps_out"])
    if min(width, height, frames) <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("width, height, frames and fps_out must be positive")
    stem = Path(report.get("video") or report.get("camera") or "").stem
    config = resolve_zone_config(read_json(args.zones), stem, allow_single_entry=True)
    if config.get("camera") and report.get("camera") and config["camera"] != report["camera"]:
        raise ValueError("camera in zones file differs from report.json")
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "stop.json"
        write_json(path, config)
        settings = load_settings(path, width, height)
    ref_w, ref_h = config["reference_size"]
    settings["exclusion_areas"] = [[(x * width / ref_w, y * height / ref_h) for x, y in poly]
                                   for poly in config.get("exclusion_areas", ())]
    lookup, vectors = load_features(args.embeddings, args.appearance)
    detections = read_detections(args.detections, settings, frames, width, height)
    histories, removed, rejected = build_tracklets(detections, settings, lookup, vectors, frames, fps, args.local_gap)
    groups = {}
    for key, observations in histories.items():
        groups[key] = Group({key}, observations, {obs.frame for obs in observations})
        update_gallery(groups[key], vectors)
    links = []
    stitch_motion(groups, vectors, fps, args.short_gap, links)
    stitch_motion(groups, vectors, fps, args.stationary_gap, links, stationary=True)
    backward_pass(groups, vectors, settings, args, fps, frames - 1, links)
    stitch_appearance(groups, vectors, args, fps, links)
    summary, observations = write_results(args.out, groups, links, len(histories), removed, report, fps, args, settings)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.video:
        preview(args.video, args.out, observations, rejected if args.show_rejected else {}, report, fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("detections", "embeddings", "report", "zones", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="original video, to render an optional ID preview")
    parser.add_argument("--start", type=datetime.fromisoformat, help="video start for clock-aligned 15-minute intervals")
    parser.add_argument("--show-rejected", action="store_true", help="show boxes rejected by zones or deduplication in grey")
    parser.add_argument("--appearance", choices=("combined", "dino", "hsv"), default="combined")
    parser.add_argument("--local-gap", type=float, default=1.2, help="max online gap in seconds")
    parser.add_argument("--short-gap", type=float, default=3.0, help="max offline gap for geometry-only stitching")
    parser.add_argument("--stationary-gap", type=float, default=12.0, help="max gap for an unambiguous stationary continuation")
    parser.add_argument("--similarity", type=float, default=0.76, help="minimum appearance score for a long link")
    parser.add_argument("--margin", type=float, default=0.045, help="minimum lead over the next appearance candidate")
    parser.add_argument("--min-fragment", type=float, default=0.8, help="minimum observed fragment seconds for appearance matching")
    parser.add_argument("--min-wait", type=float, default=8.0, help="minimum observed seconds in the waiting zone to count a person")
    parser.add_argument("--initial-window", type=float, default=3.0, help="seconds to observe the starting group")
    parser.add_argument("--visit-gap", type=float, default=18.0, help="unobserved gap after which a visit ends as lost")
    parser.add_argument("--hold-gap", type=float, default=1.5, help="maximum short occlusion carried into estimated occupancy")
    parser.add_argument("--backtrack-gap", type=float, default=6.0, help="maximum gap when checking preceding tracklets")
    args = parser.parse_args()
    values = (args.local_gap, args.short_gap, args.stationary_gap, args.min_fragment, args.min_wait,
              args.similarity, args.margin, args.initial_window, args.visit_gap, args.hold_gap, args.backtrack_gap)
    if not all(math.isfinite(value) and value > 0 for value in values) or args.similarity > 1 or args.margin > 1:
        parser.error("thresholds must be finite and positive; similarity and margin must be at most 1")
    if args.short_gap < args.local_gap:
        parser.error("--short-gap must be at least --local-gap")
    if args.hold_gap > args.visit_gap:
        parser.error("--hold-gap must not exceed --visit-gap")
    if args.backtrack_gap > args.visit_gap:
        parser.error("--backtrack-gap must not exceed --visit-gap")
    if args.show_rejected and args.video is None:
        parser.error("--show-rejected requires --video")
    try:
        run(args)
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
