#!/usr/bin/env python3
"""Run BoT-SORT + DINOv2/HSV and stop_count using the new zone format."""

import argparse
import json
import math
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from convert_zones import convert, polygon, read_json, write_json
from stop_count import load_settings


VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".m4v", ".ts"}
ARTIFACTS = ("detections_pre.csv", "embeddings.npz", "report.json")


def find_videos(source, output):
    if source.is_file() and source.suffix.lower() in VIDEO_EXT:
        videos = [source]
    elif source.is_dir():
        videos = sorted(
            path for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_EXT and output not in path.parents
        )
    else:
        videos = []
    if not videos:
        raise ValueError(f"no video files at {source}")
    if len({video.stem.casefold() for video in videos}) != len(videos):
        raise ValueError("videos must have distinct filenames without extensions")
    return videos


def resolve_zone_configs(path, videos):
    folder = path.is_dir()
    shared = None if folder else read_json(path)
    configs = {}
    for video in videos:
        stem = video.stem
        config_path = path / f"stop_{stem}.json" if folder else path
        try:
            source = read_json(config_path) if folder else shared
            configs[stem] = resolve_zone_config(source, stem, allow_single_entry=folder or len(videos) == 1)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{stem} ({config_path}): {error}") from error
    return configs


def resolve_zone_config(source, stem, *, allow_single_entry):
    if not isinstance(source, dict):
        raise ValueError("zones JSON must be an object")
    if "reference_size" in source:
        return source
    if "size" in source and "zones" in source:
        return convert(source)
    if stem in source:
        entry = source[stem]
    else:
        pattern = re.compile(re.escape(stem) + r"_\d+(?:_overlay)?$")
        keys = [key for key in source if pattern.fullmatch(key)]
        if not keys and allow_single_entry and len(source) == 1:
            keys = list(source)
        if len(keys) != 1:
            raise ValueError(f"expected one matching video entry, found {len(keys)}")
        entry = source[keys[0]]
    if not isinstance(entry, dict):
        raise ValueError("the video entry must be an object")
    return entry if "reference_size" in entry else convert(entry)


def prepare_zones(configs, temporary):
    detector_zones, counter_zones = {}, {}
    for number, (stem, config) in enumerate(configs.items()):
        try:
            width, height = config["reference_size"]
            if any(type(value) is not int or value <= 0 for value in (width, height)):
                raise ValueError("reference_size must contain two positive integers")
            exclusions = [
                {"type": "ad", "points": polygon(points, width, height)}
                for points in config.get("exclusion_areas", [])
            ]
            path = temporary / f"stop_{number}.json"
            write_json(path, config)
            load_settings(path, width, height)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{stem}: {error}") from error
        detector_zones[stem] = {"size": [width, height], "zones": exclusions}
        counter_zones[stem] = path
    legacy_file = temporary / "ad_only.json"
    write_json(legacy_file, detector_zones)
    return legacy_file, counter_zones


def file_stamp(path):
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    return status.st_mtime_ns, status.st_size


def embedding_count(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        vectors = archive["vec"]
        if vectors.size and (vectors.ndim != 2 or vectors.shape[1] != 1920):
            raise ValueError("unexpected vector dimensions for HSV + DINOv2-base")
        return len(vectors)


def draw_zone_frame(frame, config_path):
    import cv2
    import numpy as np

    colors = {"waiting": (109, 238, 55), "approach": (255, 178, 60), "ad": (70, 85, 255)}
    height, width = frame.shape[:2]
    config = read_json(config_path)
    settings = load_settings(config_path, width, height)
    ref_w, ref_h = config["reference_size"]
    regions = [
        ("ad", f"ad_{index}", [(x * width / ref_w, y * height / ref_h) for x, y in points])
        for index, points in enumerate(config.get("exclusion_areas", []), 1)
    ]
    regions += [("waiting", "waiting", settings["waiting_area"])]
    regions += [("approach", name, points) for name, points in settings["approaches"].items()]
    paint = frame.copy()
    drawn = [(kind, label, np.rint(points).astype(np.int32)) for kind, label, points in regions]
    for kind, _, points in drawn:
        cv2.fillPoly(paint, [points], colors[kind])
    cv2.addWeighted(paint, 0.20, frame, 0.80, 0, dst=frame)
    for kind, label, points in drawn:
        cv2.polylines(frame, [points], True, colors[kind], max(2, width // 800), cv2.LINE_AA)
        x, y = points[0]
        anchor = (int(min(max(x + 6, 4), max(width - 100, 4))), int(min(max(y + 21, 22), height - 4)))
        ascii_label = label.encode("ascii", "replace").decode("ascii")
        cv2.putText(frame, ascii_label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, ascii_label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def render_zone_checks(videos, configs, output):
    from shutil import copyfile
    import cv2
    import numpy as np
    from frame_quality import preview_frames

    def save(target, frame):
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError(f"Could not encode {target}")
        target.write_bytes(encoded.tobytes())

    for video in videos:
        capture = cv2.VideoCapture(str(video))
        try:
            good, attempts = preview_frames(capture)
        finally:
            capture.release()
        folder = output / video.stem
        folder.mkdir(parents=True, exist_ok=True)
        if not good:
            write_json(folder / "stop_zones_check_quality.json", {"selected_seconds": [], "attempts": attempts})
            raise ValueError(f"{video.name}: no usable frame for the zone preview")
        frames = [draw_zone_frame(frame, configs[video.stem]) for _, frame in good]
        target = folder / "stop_zones_check.jpg"
        backup = folder / "stop_zones_check_before_multi.jpg"
        metadata = folder / "stop_zones_check_quality.json"
        if target.exists() and not backup.exists() and not metadata.exists():
            copyfile(target, backup)
        save(target, frames[0])
        width = min(frames[0].shape[1], 850)
        height = round(width * frames[0].shape[0] / frames[0].shape[1])
        sheet = np.full((((len(frames) + 1) // 2) * height, width * 2, 3), 26, np.uint8)
        for index, ((seconds, _), frame) in enumerate(zip(good, frames)):
            tile = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            label = f"+{seconds:.1f} s" if seconds is not None else f"Frame {index + 1}"
            cv2.rectangle(tile, (0, 0), (175, 38), (25, 25, 25), -1)
            cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .68, (255, 255, 255), 2, cv2.LINE_AA)
            y, x = index // 2 * height, index % 2 * width
            sheet[y:y + height, x:x + width] = tile
        montage = folder / "stop_zones_check_frames.jpg"
        save(montage, sheet)
        write_json(folder / "zones_for_video.json", read_json(configs[video.stem]))
        write_json(metadata, {"selected_seconds": [seconds for seconds, _ in good], "attempts": attempts})
        print(f"{video.name}: {len(good)} пригодных кадров из {len(attempts)} — {montage}", flush=True)


def run(args):
    source, output = args.input.resolve(), args.out.resolve()
    if source == output:
        raise ValueError("--input and --out must be different paths")
    videos = find_videos(source, output)
    configs = resolve_zone_configs(args.zones, videos)
    if args.check_zones:
        with TemporaryDirectory(prefix="stop_zones_") as directory:
            _, counter_zones = prepare_zones(configs, Path(directory))
            render_zone_checks(videos, counter_zones, output)
        return
    scripts = Path(__file__).resolve().parent
    detector = args.detector_script.resolve() if args.detector_script else scripts / "botreid_zones_dino.py"
    counter = scripts / "stop_count.py"
    passenger_counter = scripts / "stop_passenger_flow.py"
    required_scripts = (detector, counter, passenger_counter) if args.passenger_flow else (detector, counter)
    for script in required_scripts:
        if not script.is_file():
            raise ValueError(f"required script not found: {script}")
    with TemporaryDirectory(prefix="stop_zones_") as directory:
        legacy_file, counter_zones = prepare_zones(configs, Path(directory))
        previous = {
            output / video.stem / name: file_stamp(output / video.stem / name)
            for video in videos for name in ARTIFACTS
        }
        command = [
            sys.executable, str(detector), "--input", str(source), "--out", str(output), "--zones", str(legacy_file),
            "--fps", str(args.fps), "--weights", args.weights, "--device", args.device,
            "--dump-emb", "--link-emb", "hsv+dinov2",
        ]
        if args.no_preview:
            command.append("--no-preview")
        else:
            command += ["--preview-fps", str(args.preview_fps or args.fps)]
        if len(configs) == 1:
            camera = next(iter(configs.values())).get("camera")
            if camera:
                command += ["--camera", camera]
        if args.link_k is not None:
            command += ["--link-k", str(args.link_k)]
        print(f"Детекции и эмбеддинги для {len(videos)} видео", flush=True)
        subprocess.run(command, check=True)

        failures = []
        for video in videos:
            folder = output / video.stem
            stale = []
            for name in ARTIFACTS:
                artifact = folder / name
                stamp = file_stamp(artifact)
                if stamp is None or stamp == previous[artifact] or stamp[1] == 0:
                    stale.append(name)
            if stale:
                failures.append(f"{video.name}: missing or unchanged detector outputs: {', '.join(stale)}")
                continue
            try:
                count = embedding_count(folder / "embeddings.npz")
            except (KeyError, TypeError, OSError, ValueError) as error:
                failures.append(f"{video.name}: invalid embeddings.npz: {error}")
                continue
            if count:
                print(f"{video.name}: сохранено эмбеддингов {count}", flush=True)
            else:
                print(f"{video.name}: не сохранилось эмбеддингов на чистых кадрах", flush=True)
            counter_command = [
                sys.executable, str(counter), "--detections", str(folder / "detections_pre.csv"),
                "--report", str(folder / "report.json"), "--zones", str(counter_zones[video.stem]),
                "--out", str(folder / "stop_count"),
            ]
            if args.start:
                counter_command += ["--start", args.start]
            print(f"Заполненность и приходы для {video.name}", flush=True)
            if subprocess.run(counter_command).returncode != 0:
                failures.append(f"{video.name}: stop_count failed")
            if args.passenger_flow:
                passenger_command = [
                    sys.executable, str(passenger_counter), "--detections", str(folder / "detections_pre.csv"),
                    "--embeddings", str(folder / "embeddings.npz"), "--report", str(folder / "report.json"),
                    "--zones", str(counter_zones[video.stem]), "--out", str(folder / "passenger_flow"),
                ]
                if args.start:
                    passenger_command += ["--start", args.start]
                if subprocess.run(passenger_command).returncode != 0:
                    failures.append(f"{video.name}: stop_passenger_flow failed")
        if failures:
            raise ValueError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", required=True, type=Path, help="one video or a folder of videos")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--zones", required=True, type=Path, help="stop_*.json, a directory of them, or typed zones.json")
    parser.add_argument("--detector-script", type=Path, help="path to botreid_zones_dino.py if it is elsewhere")
    parser.add_argument("--fps", type=float, default=8.0, help="target detection FPS")
    parser.add_argument("--weights", default="yolo11l.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--link-k", type=int, help="set the detector's embedding gallery size")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--passenger-flow", action="store_true", help="write passenger, walking-departure and passer-by counts")
    parser.add_argument("--check-zones", action="store_true", help="save zone previews from the actual first video frames without starting YOLO")
    parser.add_argument("--preview-fps", type=float, help="playback FPS for the original detector's preview")
    parser.add_argument("--start", help="ISO start time for the counter if the video's filename has no timestamp")
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in (args.fps, args.preview_fps if args.preview_fps is not None else args.fps)):
        parser.error("FPS must be finite and positive")
    if args.link_k is not None and args.link_k <= 0:
        parser.error("--link-k must be positive")
    if args.start and args.input.is_dir():
        parser.error("--start applies to one input video")
    try:
        if args.start:
            datetime.fromisoformat(args.start)
        run(args)
    except (ImportError, OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
