#!/usr/bin/env python3
"""Draft and visually review typed stop zones using an OpenAI-compatible vision API."""

import argparse
import base64
import io
import json
import os
import re
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from convert_zones import convert, polygon, write_json


SCHEMA = """Return one JSON object only, with this structure:
{"zones":[{"type":"waiting","points":[[x,y],...]},
          {"type":"approach","name":"left_sidewalk","points":[[x,y],...]},
          {"type":"ad","points":[[x,y],...]}]}
Use coordinates from 0 to 1000 on both axes, origin at the top left.
Use 3 or more distinct vertices in order around each polygon. Do not repeat the first vertex.
Return exactly one waiting polygon and at least one visible approach.
Approach names must be distinct. Return ad polygons only for visible glass or screens.
When clearly visible add optional top-level bus_service_area (polygon on the road along the boarding curb),
pedestrian_exit_areas (list of polygons on visible pedestrian exits), and group_exit_gates
(object mapping direction names to two endpoints across the outward path, just before occlusion).
Order a vertical gate top to bottom for rightward exits, a horizontal gate right to left for downward exits.
Use the same 0..1000 coordinates. Omit optional features if uncertain."""

GEOMETRY = """Map a fixed public transport stop from its static geometry.
The waiting zone is the part of the walkable pavement where passengers stand or sit.
Include the ground by the bench and the foot positions of seated passengers.
Use the curb, shelter footprint and visible paving as boundaries. Exclude the road.
Approaches are separate connected strips of the visible sidewalk leading into the waiting zone.
Make them touch a real entry edge of the waiting zone and avoid overlap with its interior.
Do not label invisible or assumed sidewalks. Leave space on each approach for several detections.
For ad polygons trace the fixed surfaces of the shelter glass and screens.
Continue fixed edges behind temporary occlusions. People, vehicles and shadows must not reshape any zone.
Glass can project behind a real person. Keep ad polygons separate from the walkable ground labels."""

COLORS = {"waiting": (34, 233, 164), "approach": (61, 170, 255), "ad": (255, 99, 75)}


def decode(text, size):
    text = text.strip().split("</think>")[-1].strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            text = match[1]
    obj = json.loads(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("zones"), list):
        raise ValueError("expected a JSON object with a zones list")
    width, height = size
    zones = []
    for zone in obj["zones"]:
        if not isinstance(zone, dict) or zone.get("type") not in COLORS:
            raise ValueError("each zone needs a valid type")
        points = polygon(zone["points"], 1000, 1000)
        item = {
            "type": zone["type"],
            "points": [[round(x * width / 1000), round(y * height / 1000)] for x, y in points],
        }
        if item["type"] == "approach":
            item["name"] = zone["name"]
        zones.append(item)
    result = {"size": list(size), "zones": zones}
    def pixels(points):
        return [[round(x * width / 1000), round(y * height / 1000)] for x, y in points]
    if obj.get("bus_service_area"):
        result["bus_service_area"] = polygon(pixels(polygon(obj["bus_service_area"], 1000, 1000)), width, height)
    if obj.get("pedestrian_exit_areas"):
        result["pedestrian_exit_areas"] = [polygon(pixels(polygon(area, 1000, 1000)), width, height)
                                            for area in obj["pedestrian_exit_areas"]]
    if obj.get("group_exit_gates"):
        gates = {}
        for name, pair in obj["group_exit_gates"].items():
            if len(pair) != 2 or any(len(p) != 2 or any(not 0 <= v <= 1000 for v in p) for p in pair):
                raise ValueError("invalid group exit gate")
            gates[name] = pixels(pair)
            if gates[name][0] == gates[name][1]:
                raise ValueError("empty group exit gate")
        result["group_exit_gates"] = gates
    convert(result)
    check_overlap(zones, size)
    return result


def check_overlap(zones, size):
    masks = []
    waiting = None
    for zone in zones:
        if zone["type"] == "ad":
            continue
        mask = Image.new("L", (384, 384))
        points = [(round(x * 383 / size[0]), round(y * 383 / size[1])) for x, y in zone["points"]]
        ImageDraw.Draw(mask).polygon(points, fill=255)
        inner = mask.filter(ImageFilter.MinFilter(3))
        if not inner.getbbox():
            raise ValueError("waiting area or approach is too narrow to check")
        masks.append((zone["type"], zone.get("name", zone["type"]), inner))
        if zone["type"] == "waiting":
            waiting = mask.filter(ImageFilter.MaxFilter(17))
    for kind, name, inner in masks:
        if kind == "approach" and not ImageChops.multiply(waiting, inner).getbbox():
            raise ValueError(f"{name} is disconnected from the waiting area")
    for (_, a, first), (_, b, second) in combinations(masks, 2):
        overlap = ImageChops.multiply(first, second).histogram()[255]
        if overlap > 0.02 * min(first.histogram()[255], second.histogram()[255]):
            raise ValueError(f"{a} and {b} overlap in their interiors")


def overlay(image, entry):
    image = image.convert("RGBA")
    paint = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(paint)
    for zone in sorted(entry["zones"], key=lambda z: z["type"] != "ad"):
        color = COLORS[zone["type"]]
        points = [tuple(point) for point in zone["points"]]
        draw.polygon(points, fill=(*color, 45))
        draw.line(points + points[:1], fill=(*color, 255), width=max(2, image.width // 360))
        label = zone.get("name", zone["type"])
        draw.text(points[0], label, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return Image.alpha_composite(image, paint).convert("RGB")


def image_part(image, max_side):
    image = image.copy()
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=91)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")}}


def coordinate_guide(image):
    guide = image.copy()
    draw = ImageDraw.Draw(guide)
    for value in range(100, 1000, 100):
        x, y = round(value * guide.width / 1000), round(value * guide.height / 1000)
        draw.line((x, 0, x, guide.height), fill="#55a9bc")
        draw.line((0, y, guide.width, y), fill="#55a9bc")
        for point in ((x + 2, 5), (5, y + 2)):
            draw.text(point, str(value), fill="white", stroke_width=2, stroke_fill="black")
    return guide


def ask(client, model, parts):
    response = client.chat.completions.create(model=model, messages=[
        {"role": "system", "content": GEOMETRY + "\n\n" + SCHEMA},
        {"role": "user", "content": parts},
    ], max_tokens=4000)
    return response.choices[0].message.content or ""


def annotate(client, args):
    import numpy as np
    from frame_quality import frame_problem
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    problem = frame_problem(np.asarray(image)[:, :, ::-1])
    if problem is not None:
        raise ValueError(f"possible frame corruption ({problem}): {args.image}")
    original = image_part(image, args.max_side)
    draft = ask(client, args.model, [
        {"type": "text", "text": "First pass. Propose zones from the original frame."}, original
    ])
    review = [
        {"type": "text", "text": (
            "Second pass. Audit the draft against the original frame. Check the curb and visible paths, "
            "bench foot positions, reflections and actual contacts between waiting and approaches. "
            "Inspect both lower corners closely. Trace the foreground pavement right to the visible "
            "frame edge where appropriate. The bottom midpoint of a box around a nearby passenger "
            "can project in front of a glass panel. Preserve real foreground standing positions. "
            "Do not truncate a polygon at the side of an advertising panel when pavement continues. "
            "Return the complete corrected JSON, even if no changes are needed. Draft:\n" + draft
        )},
        original,
        {"type": "text", "text": "Same uncropped frame with a 0..1000 coordinate grid. Use it to verify vertex locations."},
        image_part(coordinate_guide(image), args.max_side),
    ]
    try:
        entry = decode(draft, image.size)
    except (ValueError, KeyError, TypeError) as error:
        review.append({"type": "text", "text": f"Draft validation failed: {error}. Repair these problems."})
    else:
        review.extend([
            {"type": "text", "text": "Draft overlay: green waiting, blue approaches, red glass/screens."},
            image_part(overlay(image, entry), args.max_side),
        ])
    corrected = ask(client, args.review_model or args.model, review)
    args.out.mkdir(parents=True, exist_ok=True)
    key = args.key or args.image.stem
    (args.out / "draft_response.txt").write_text(draft, encoding="utf-8")
    (args.out / "review_response.txt").write_text(corrected, encoding="utf-8")
    entry = decode(corrected, image.size)
    overlay(image, entry).save(args.out / "overlay.jpg", quality=92)
    write_json(args.out / "zones.json", {key: entry})
    return args.out / "zones.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="an original, unmarked frame from the camera")
    parser.add_argument("--out", required=True, type=Path, help="a new directory for this annotation run")
    parser.add_argument("--key", help="video key used in zones.json instead of the image stem")
    parser.add_argument("--model", default=os.getenv("POLZA_MODEL"), help="provider model ID for the draft")
    parser.add_argument("--review-model", help="provider model ID for the visual review, defaults to --model")
    parser.add_argument("--base-url", default=os.getenv("POLZA_BASE_URL", "https://polza.ai/api/v1"))
    parser.add_argument("--max-side", type=int, default=1568)
    args = parser.parse_args()
    api_key = os.getenv("POLZA_API_KEY")
    if not args.model or not api_key:
        parser.error("provide --model or POLZA_MODEL, and set POLZA_API_KEY")
    if args.max_side <= 0:
        parser.error("--max-side must be positive")
    if (args.out / "zones.json").exists():
        parser.error("choose a new --out directory to keep the previous annotation")
    try:
        from openai import APIError, OpenAI
    except ImportError:
        parser.exit(2, "Error: install openai in the current Python environment\n")
    try:
        client = OpenAI(base_url=args.base_url, api_key=api_key, timeout=180, max_retries=2)
        print(annotate(client, args))
    except (APIError, OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
