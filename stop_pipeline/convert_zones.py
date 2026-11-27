#!/usr/bin/env python3
"""Convert typed camera zones to one stop_count JSON per video."""

import argparse
import json
import math
import re
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def polygon(points, width, height):
    if isinstance(points, list) and len(points) > 1 and points[0] == points[-1]:
        points = points[:-1]
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("a polygon needs at least three vertices")
    result = []
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("every vertex must be a pair [x, y]")
        x, y = point
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in (x, y)):
            raise ValueError("vertex coordinates must be finite numbers")
        if not (0 <= x <= width and 0 <= y <= height):
            raise ValueError(f"vertex {point} is outside {width} × {height}")
        result.append([x, y])
    if len({tuple(point) for point in result}) != len(result):
        raise ValueError("a polygon contains repeated vertices")

    edges = list(zip(result, result[1:] + result[:1]))
    area2 = sum(a[0] * b[1] - a[1] * b[0] for a, b in edges)
    if abs(area2) <= 1e-6:
        raise ValueError("a polygon has zero area")
    for i, (a, b) in enumerate(edges):
        for j in range(i + 2, len(edges)):
            if i == 0 and j == len(edges) - 1:
                continue
            c, d = edges[j]
            if intersects(a, b, c, d):
                raise ValueError("a polygon crosses itself")
    return result


def intersects(a, b, c, d):
    def orientation(p, q, r):
        value = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 0 if abs(value) <= 1e-8 else (1 if value > 0 else -1)

    def between(p, q, r):
        return all(min(a, b) - 1e-8 <= x <= max(a, b) + 1e-8 for a, b, x in zip(p, q, r))

    ab_c, ab_d = orientation(a, b, c), orientation(a, b, d)
    cd_a, cd_b = orientation(c, d, a), orientation(c, d, b)
    return (ab_c * ab_d < 0 and cd_a * cd_b < 0) or any(
        side == 0 and between(p, q, r)
        for side, p, q, r in ((ab_c, a, b, c), (ab_d, a, b, d), (cd_a, c, d, a), (cd_b, c, d, b))
    )


def convert(entry, layout=None):
    width, height = entry["size"]
    if any(type(value) is not int or value <= 0 for value in (width, height)):
        raise ValueError("size must be [width, height] in pixels")
    if layout is not None and layout["size"] != [width, height]:
        raise ValueError("layout and source reference sizes differ")
    source = entry["zones"]
    zones = source if layout is None else [z for z in source if z["type"] in {"ad", "exclusion"}] + layout["zones"]
    waiting, approaches, excludes = [], {}, []
    for zone in zones:
        kind = zone["type"]
        if kind not in {"waiting", "approach", "ad", "exclusion"}:
            raise ValueError(f"unknown zone type {kind!r}")
        points = polygon(zone["points"], width, height)
        if kind == "waiting":
            waiting.append(points)
        elif kind == "approach":
            name = zone["name"]
            if not isinstance(name, str) or not name.strip() or name in approaches:
                raise ValueError("approach names must be nonempty and distinct")
            approaches[name] = points
        else:
            excludes.append(points)
    if len(waiting) != 1 or not approaches:
        raise ValueError("need one waiting zone and at least one named approach; ad zones alone are insufficient")
    camera = (layout or entry).get("camera") or entry.get("camera")
    config = {"camera": camera} if camera else {}
    config.update(
        reference_size=[width, height], waiting_area=waiting[0], approaches=approaches,
        exclusion_areas=excludes, min_confidence=0.3,
        min_area_at_reference=round(4000 * width * height / (2560 * 1440)),
        gap_seconds=2.5, dwell_seconds=8, confirmation_window_seconds=25, smoothing_seconds=2,
    )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="zones.json keyed by video name")
    parser.add_argument("--layout", type=Path, help="one typed layout for selected videos, or layouts keyed by video name")
    parser.add_argument("--key", action="append", help="select a video key; repeat for several videos")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        entries = read_json(args.source)
        layouts = read_json(args.layout) if args.layout else {}
        shared_layout = layouts if "size" in layouts and "zones" in layouts else None
        if shared_layout is not None and not args.key:
            raise ValueError("use --key to select each video that shares this layout")
        keys = list(dict.fromkeys(args.key or (layouts if args.layout else entries)))
        if not keys:
            raise ValueError("no video keys selected")
        outputs = {}
        for key in keys:
            name = "stop_" + re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", key).rstrip(". ") + ".json"
            if name in outputs:
                raise ValueError(f"output filename collision for {key}")
            try:
                outputs[name] = convert(entries[key], shared_layout or layouts.get(key))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{key}: {error}") from error
        args.out.mkdir(parents=True, exist_ok=True)
        for name, config in outputs.items():
            path = args.out / name
            write_json(path, config)
            print(path)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
