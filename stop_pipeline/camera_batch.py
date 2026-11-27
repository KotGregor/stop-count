"""One zone file per fixed camera, one output directory per recording."""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from botreid_stop_zones import VIDEO_EXT
from convert_zones import convert, read_json, write_json
from readable_report import batch_report, video_report

HERE = Path(__file__).resolve().parent
STAMP = re.compile(r"_(\d{2}\.\d{2}\.\d{4})_(\d{2})\.\d{2}\.\d{2}")


def call(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def inventory(root, selected):
    groups = defaultdict(list)
    for file in sorted(root.iterdir()):
        if file.is_file() and file.suffix.lower() in VIDEO_EXT:
            match = STAMP.search(file.stem)
            camera = file.stem[:match.start()] if match else file.stem
            if not selected or selected == camera:
                groups[camera].append(file)
    if not groups:
        raise ValueError(f"No matching videos in {root}")
    for camera, files in groups.items():
        if len({p.stem for p in files}) != len(files):
            raise ValueError(f"Duplicate output names for {camera}")
    return groups


def choose_frame(files, target, args, model):
    import cv2
    from frame_quality import position_checks
    day = [p for p in files if (match := STAMP.search(p.stem)) and 9 <= int(match[2]) < 16]
    best = None
    rejected = 0
    for candidates in (day, [file for file in files if file not in day]):
        for file in candidates:
            cap = cv2.VideoCapture(str(file))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                duration = frames / fps if fps > 0 and frames > 0 else 0
                for i in range(args.samples):
                    target_seconds = duration * (i + 0.5) / args.samples
                    for seconds, image, problem in position_checks(cap, (target_seconds, target_seconds + 1, target_seconds + 3)):
                        if problem is not None:
                            rejected += 1
                            continue
                        prediction = model.predict(image, classes=[0], conf=0.20, device=args.device, verbose=False)[0]
                        light = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean()
                        score = (len(prediction.boxes), abs(light - 130))
                        if best is None or score < best[0]:
                            best = score, file.name, seconds, image
                        break
            finally:
                cap.release()
        if best is not None:
            break
    if best is None or not cv2.imwrite(str(target), best[3]):
        raise ValueError(f"Cannot save reference image for {target}")
    write_json(target.with_suffix(".json"), {"video": best[1], "seconds": best[2],
                                           "detected_people": best[0][0], "rejected_frames": rejected})


def prepare_camera(camera, files, args, model):
    folder = args.data.resolve() / "cameras" / camera
    zones = folder / "zones.json"
    if args.mode in ("all", "zones", "zone-previews") and not zones.exists():
        missing = [name for name in ("POLZA_API_KEY", "POLZA_MODEL") if not os.getenv(name)]
        if missing:
            raise ValueError("Не заданы переменные для новой разметки: " + ", ".join(missing))
        folder.mkdir(parents=True, exist_ok=True)
        ref = folder / "reference.jpg"
        if ref.exists():
            import cv2
            from frame_quality import frame_problem
            original = cv2.imread(str(ref))
            if original is None or frame_problem(original):
                ref = folder / "reference_filtered.jpg"
        if not ref.exists():
            if model is None:
                from ultralytics import YOLO
                model = YOLO(args.weights)
            choose_frame(files, ref, args, model)
        with TemporaryDirectory(dir=folder) as tmp:
            call("zone_api_stop.py", ref, "--out", tmp, "--key", camera)
            entry = read_json(Path(tmp) / "zones.json")[camera]
            cfg = convert(entry)
            cfg["camera"] = camera
            for key in ("bus_service_area", "pedestrian_exit_areas", "group_exit_gates"):
                if key in entry:
                    cfg[key] = entry[key]
            for path in Path(tmp).iterdir():
                if path.name != "zones.json":
                    path.replace(folder / path.name)
            staging = Path(tmp) / "final.json"
            write_json(staging, cfg)
            staging.replace(zones)
    return zones, model


def process_video(file, camera, out, zones, cfg, args):
    import cv2
    cap = cv2.VideoCapture(str(file))
    try:
        w, h = (cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    rw, rh = cfg["reference_size"]
    if min(w, h) <= 0 or abs((w / h) / (rw / rh) - 1) > 0.01:
        raise ValueError(f"Check reference alignment for {file.name}: {w}x{h} vs {rw}x{rh}")
    base = [file, "--zones", zones, "--out", out]
    call("botreid_stop_zones.py", "--input", *base, "--check-zones")
    if args.mode in ("check", "zone-previews"):
        return
    call("botreid_stop_zones.py", "--input", *base, "--fps", args.fps, "--weights", args.weights,
         "--device", args.device, "--passenger-flow", *([] if args.preview else ["--no-preview"]))
    run = out / file.stem
    call("unique_stop_count.py", "--detections", run / "detections_pre.csv", "--report", run / "report.json",
         "--embeddings", run / "embeddings.npz", "--zones", zones, "--out", run / "unique_waiters",
         *(["--video", file] if args.preview else []))
    video_report(run, camera, file.stem)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["list", "zones", "check", "zone-previews", "analyze", "all", "report"])
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runs", type=Path, help="output directory for video runs and summary.html")
    p.add_argument("--camera", default="")
    p.add_argument("--weights", default="yolo11l.pt")
    p.add_argument("--device", default="0")
    p.add_argument("--fps", type=float, default=8)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    if args.samples < 1 or args.fps <= 0:
        p.error("samples and fps must be positive")
    runs = args.runs.resolve() if args.runs else args.data.resolve() / "runs"
    all_cameras = inventory(args.input.resolve(), "")
    selected = {name: files for name, files in all_cameras.items() if not args.camera or name == args.camera}
    if not selected:
        p.error(f"Unknown camera: {args.camera}")
    if args.mode == "report":
        batch_report(runs, selected, {})
        print(runs / "summary.html")
        return
    model, failures = None, {}
    errors = (OSError, ValueError, KeyError, subprocess.CalledProcessError)
    for camera, files in selected.items():
        print(f"{camera}: {len(files)}", flush=True)
        if args.mode == "list":
            continue
        try:
            zones, model = prepare_camera(camera, files, args, model)
            if args.mode == "zones":
                continue
            cfg = read_json(zones)
        except errors as error:
            message = f"Ошибка разметки: {error}"
            print(f"{camera}: {message}", file=sys.stderr)
            failures.update(dict.fromkeys(files, message))
            continue
        for file in files:
            try:
                process_video(file, camera, runs / camera, zones, cfg, args)
            except errors as error:
                print(f"{file.name}: {error}", file=sys.stderr)
                failures[file] = f"Ошибка обработки: {error}"
    if args.mode in ("all", "analyze"):
        batch_report(runs, all_cameras, failures)
        print(runs / "summary.html")
    if failures:
        p.exit(1, f"Не обработано записей: {len(failures)}\n")


if __name__ == "__main__":
    main()
