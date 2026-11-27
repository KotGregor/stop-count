"""Build local HTML reports from the pipeline CSV and JSON files."""

import csv
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from urllib.parse import quote

from convert_zones import read_json


COLUMNS = (
    ("interval_start", "Интервал"),
    ("observed_seconds", "Наблюдение"),
    ("unique_waiters", "Уникальных ждали"),
    ("mean_waiting", "В среднем в зоне"),
    ("sustained_peak_waiting", "Устойчивый пик"),
    ("waiting_at_end", "Ждали в конце"),
    ("toward_bus", "К автобусу"),
    ("away_from_bus", "От автобуса"),
    ("boarded_probable", "Вероятно сели"),
    ("alighted_probable", "Вероятно вышли"),
    ("unresolved_departure", "На проверку"),
    ("left_on_foot", "Ушли пешком"),
    ("passed_by", "Прошли мимо"),
    ("groups_toward_edge", "Движения групп"),
)


def csv_rows(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        return {row["interval_start"]: row for row in csv.DictReader(source, delimiter=";")}


def field(key, value):
    if value is None or value == "":
        return "—"
    if key == "observed_seconds":
        minutes, seconds = divmod(round(float(value)), 60)
        return f"{minutes} мин {seconds:02d} с"
    if key == "mean_waiting":
        return f"{float(value):.2f}".replace(".", ",")
    if key == "interval_start":
        if value.isascii() and value.isdigit():
            minute = int(value) // 60
            return f"+{minute:02d}:00–+{minute + 15:02d}:00"
        start = datetime.fromisoformat(value)
        end = start + timedelta(minutes=15)
        return f"{start:%d.%m.%Y %H:%M}–{end:%H:%M}"
    return str(value)


def table(rows, extra=()):
    columns = (*extra, *COLUMNS)
    header = "".join(f"<th scope='col'>{escape(label)}</th>" for _, label in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(field(key, row.get(key)))}</td>" for key, _ in columns) + "</tr>"
        for row in rows
    )
    return f"<div class='table'><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>"


def page(path, title, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;color:#172b36;background:#f4f7f8;margin:24px}}
h1{{font-size:26px;overflow-wrap:anywhere}} h2{{font-size:19px}} a{{color:#145c86}}
.table{{overflow:auto;background:white;border:1px solid #cbd9df;border-radius:8px}}
table{{border-collapse:collapse;width:100%}} th,td{{padding:9px 11px;border-bottom:1px solid #e1e9ed;text-align:right}}
th{{background:#dfedf2}} td:first-child,th:first-child{{text-align:left}} tr:nth-child(even){{background:#f7fafb}}
</style>
<h1>{escape(title)}</h1>
{content}
<p>Тире означает, что метрика ещё не рассчитана. Ноль означает, что скрипт не засчитал событий.
Интервал может быть неполным. Смотрите столбец «Наблюдение».</p>
<p>Для карты спроса используйте число уникальных ожидавших за интервал.
Движения к автобусу и от него учитываются по траекториям у конкретного автобуса.
Один человек может попасть в несколько автобусных эпизодов. Вероятные посадки и высадки оцениваются отдельно.</p>
</html>
""", encoding="utf-8")


def video_report(run, camera, video):
    passengers = csv_rows(run / "passenger_flow" / "passengers_15min.csv")
    unique = csv_rows(run / "unique_waiters" / "unique_waiters_15min.csv")
    rows = [{"camera_label": camera, "video_label": video, **passengers.get(key, {}), **unique.get(key, {})}
            for key in sorted(passengers.keys() | unique.keys())]
    if rows:
        summary_file = run / "passenger_flow" / "passengers_summary.json"
        summary = read_json(summary_file) if summary_file.is_file() else {}
        fps = summary.get("fps_out", "—")
        stops = summary.get("bus_stops", "—")
        links = [
            ("stop_zones_check_frames.jpg", "Зоны на нескольких кадрах"),
            ("unique_waiters/unique_waiters_15min.csv", "Уникальные ожидавшие"),
            ("passenger_flow/passengers_15min.csv", "Интервалы"),
            ("passenger_flow/passenger_events.csv", "Журнал событий"),
            ("passenger_flow/bus_directions_1min.csv", "Движения по минутам"),
            ("passenger_flow/bus_directions_by_stop.csv", "Движения по автобусам"),
        ]
        nav = " · ".join(f"<a href='{quote(path)}'>{label}</a>" for path, label in links if (run / path).is_file())
        page(run / "report.html", video,
             f"<p>Камера {escape(camera)} · {escape(str(fps))} FPS · Остановок автобуса {escape(str(stops))}</p>"
             f"<p>{nav}</p>{table(rows)}")
    return rows, bool(passengers and unique)


def batch_report(runs, inventory, failures):
    all_rows, entries = [], []
    complete = 0
    for camera, videos in inventory.items():
        for video in videos:
            run = runs / camera / video.stem
            reason = failures.get(video)
            rows, finished = [], False
            if reason is None:
                try:
                    rows, finished = video_report(run, camera, video.stem)
                except (OSError, ValueError, KeyError, csv.Error) as error:
                    reason = f"Ошибка чтения отчёта: {error}"
            complete += finished and reason is None
            if reason is None:
                all_rows.extend(rows)
            name = escape(video.name)
            if rows and reason is None:
                target = quote((run / "report.html").relative_to(runs).as_posix())
                name = f"<a href='{target}'>{name}</a>"
            status = reason or ("Посчитано" if finished else "Частичный отчёт" if rows else "Ожидает обработки")
            entries.append(f"<li>{name} · {escape(status)}</li>")
    page(runs / "summary.html", "Отчёт по остановкам",
         f"<p>Полные отчёты: {complete} из {len(entries)} видео. Обновлено {datetime.now():%d.%m.%Y %H:%M}.</p>"
         + table(all_rows, (("camera_label", "Камера"), ("video_label", "Запись")))
         + f"<h2>Список записей</h2><ul>{''.join(entries)}</ul>")
