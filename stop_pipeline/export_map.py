"""Export unique waiters per camera and clock-aligned 15-minute interval."""

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


FIELDS = ("Время", "Название остановки", "Камера", "Количество пассажиров")
CAMERA_PREFIX = re.compile(r"^О_П_№(\d+)_")
VIEW_SUFFIX = re.compile(r"_кам_\d+(?:_|$)")


def camera_key(camera):
    match = CAMERA_PREFIX.match(camera)
    return int(match[1]) if match else camera


def read_camera_names(template):
    names = {}
    with template.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, delimiter=";")
        if tuple(rows.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected map CSV header in {template}")
        for row in rows:
            camera, stop = row["Камера"].strip(), row["Название остановки"].strip()
            if not camera or not stop:
                continue
            key = camera_key(camera)
            if key in names and names[key] != (camera, stop):
                raise ValueError(f"Inconsistent names for camera {key} in {template}")
            names[key] = camera, stop
    return names


@dataclass(frozen=True)
class Interval:
    start: datetime
    camera: str
    stop: str
    unique_waiters: int
    observed_seconds: float


def collect_intervals(data, names, min_coverage):
    selected = {}
    unknown, relative = set(), set()
    duplicates = incomplete = 0
    paths = sorted(data.rglob("unique_waiters_15min.csv"))
    for path in paths:
        if not any(parent.name.startswith("runs_") for parent in path.relative_to(data).parents):
            continue
        camera = path.parents[2].name
        identity = camera_key(camera)
        if identity in names:
            camera, stop = names[identity]
        else:
            unknown.add(camera)
            raw_name = CAMERA_PREFIX.sub("", camera)
            stop = VIEW_SUFFIX.split(raw_name, maxsplit=1)[0].replace("_", " ")
            stop = " ".join(stop.split())
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source, delimiter=";")
            required = {"interval_start", "observed_seconds", "unique_waiters"}
            if not required.issubset(rows.fieldnames or ()):
                raise ValueError(f"Missing interval columns in {path}")
            for row in rows:
                key = (row["interval_start"] or "").strip()
                if key.isascii() and key.isdigit():
                    relative.add(path)
                    continue
                try:
                    start = datetime.fromisoformat(key).replace(tzinfo=None)
                    seconds = float(row["observed_seconds"])
                    count = int(row["unique_waiters"])
                    if start.minute % 15 or start.second or start.microsecond:
                        raise ValueError("timestamp is not aligned to 15 minutes")
                    if not math.isfinite(seconds) or seconds < 0 or count < 0:
                        raise ValueError("invalid observed duration or count")
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{rows.line_num}: {error}") from error
                if seconds <= 0 or seconds < min_coverage:
                    incomplete += 1
                    continue
                index = start, identity
                interval = Interval(start, camera, stop, count, seconds)
                old = selected.get(index)
                if old:
                    duplicates += 1
                    if interval.observed_seconds <= old.observed_seconds:
                        continue
                selected[index] = interval
    return selected.values(), unknown, relative, duplicates, incomplete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--template", required=True, type=Path, help="service CSV with camera and stop names")
    parser.add_argument("--out", required=True, type=Path, help="path for the exported CSV")
    parser.add_argument("--min-coverage-seconds", type=float, default=0, help="skip intervals below this observed duration")
    args = parser.parse_args()
    if not math.isfinite(args.min_coverage_seconds) or not 0 <= args.min_coverage_seconds <= 900:
        parser.error("--min-coverage-seconds must be between 0 and 900")
    if args.out.resolve() == args.template.resolve():
        parser.error("--out must differ from --template")
    try:
        names = read_camera_names(args.template)
        intervals, unknown, relative, duplicates, incomplete = collect_intervals(
            args.data, names, args.min_coverage_seconds
        )
        ordered = sorted(intervals, key=lambda item: (item.start, item.camera))
        if not ordered:
            raise ValueError(f"No dated intervals found in runs_* under {args.data}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target, delimiter=";", lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows((item.start.strftime("%d.%m.%Y %H:%M"), item.stop, item.camera, item.unique_waiters)
                             for item in ordered)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"Error: {error}\n")
    for camera in sorted(unknown):
        print(f"Камера отсутствует в шаблоне, название взято из папки: {camera}", file=sys.stderr)
    for path in sorted(relative):
        print(f"Пропущены интервалы без даты: {path}", file=sys.stderr)
    print(f"{args.out}: {len(ordered)} строк, {len({item.camera for item in ordered})} камер, "
          f"{duplicates} повторов, {incomplete} отброшено по покрытию.")
    short = sum(item.observed_seconds < 899 for item in ordered)
    if short:
        print(f"В выгрузке {short} интервалов с наблюдением короче 14 мин 59 с.")


if __name__ == "__main__":
    main()
