#!/usr/bin/env python3
"""
botreid_zones.py — кто ждёт транспорт на остановке: визиты людей по трекам BoT-SORT + Re-ID.

Сначала трекаются ВСЕ люди (YOLO + BoT-SORT + Re-ID, рамки — настоящие детекции) по ВСЕМУ видео. Зоны остановки нет:
считается весь кадр. Зоны (zones.json, например от VLM) — только места, где детектор видит ложного человека: экраны
рекламы, стёкла с отражениями. Каждый трек — «визит» (номер, с какого по какое время в кадре). Видео друг с другом не
склеиваются: кто был в кадре в начале или в конце ролика, получает пометку. Правила по порядку, первое сработавшее решает:

  1. «далеко»       площадь рамки меньше --min-area пикселей — такие кадры трека не берём. Нет ни одного кадра — трек отброшен.
  2. «реклама»      кадр трека «внутри зоны», если СЕРЕДИНЫ ВСЕХ ЧЕТЫРЁХ СТОРОН рамки лежат в зонах (допуск --ad-tol пикселей).
                    Реклама, если так в >= --ad-frames доле кадров трека — в том числе короткие треки, целиком лежащие в
                    зоне (мерцание) — И трек ни разу не выходил из зоны надолго (>= --ad-leave-sec подряд). Если был в зоне,
                    а потом вышел из неё — это тот же человек, трек целиком считается человеком. Причина в tracks_zone.csv:
                    «моргает» (пропадания >= --ad-gap с, >= --ad-blinks раз, или другие треки на этом месте в другое время),
                    «статичен» (>= --ad-static-sec с почти не двигается), иначе «внутри зоны» (отражение).
  3. автобус        по рамке автобуса в начале и в конце трека (медиана за --bus-edge-sec с, доля площади человека в автобусе):
                    начало внутри автобуса и конец внутри -> «водитель / пассажир» (не считаем);
                    начало внутри, конец вне (< --bus-overlap) -> «вышел из автобуса»;
                    начало вне, конец внутри (>= --in-bus-overlap) -> «зашёл в автобус».
  4. «короткий»     трек короче --min-track секунд. Если он зашёл в автобус -> «сел сразу».
  5. «ждал»         в кадре >= --min-dwell секунд суммарно и стоял (скорость ног < --walk-speed ростов/с) >= --stand-share
                    этого времени. Чем закончилось: сел в автобус / ушёл / остался до конца видео.
  6. «сел сразу»    не ждал, но зашёл в автобус.
  7. «обрыв»        трек начался и кончился ПОСРЕДИ кадра (не у края, не у автобуса, не в начале/конце видео), не «ждал» и не
                    дольше --min-dwell: скорее всего обрывок из-за перекрытия или мигания рамки, а не отдельный человек.
                    Не считается, но в tracks_zone.csv и сводке виден — по их числу видно, насколько мигает детекция.
  8. «прошёл»       всё остальное (прохожий: идёт, не стоит).
Конец и начало трека: «у края кадра» (рамка ближе --edge-px пикселей к границе), «у автобуса», «посреди кадра».
Считаются «ждал», «сел сразу», «вышел из автобуса»; на превью в центре их рамок — крупный номер.
Пометки: «был до начала видео» (в кадре в первые --edge-sec с), «остался до конца видео» (в последние --edge-sec с).

СКЛЕЙКА ПО МЕСТУ И ВРЕМЕНИ (до Re-ID, работает и на коротких обрывках без эмбеддингов): человек, который стоит и «мигает», появляется
в том же месте. Трек A кончился посреди кадра, трек B начался посреди кадра не позже чем через --stitch-gap с и не дальше
--stitch-dist роста (по ногам), в этом месте за время пропуска никто другой не стоял, внешность (если есть) не противоречит
(сходство >= --stitch-veto), кандидат единственный -> один человек. Отключить: --no-stitch.

ЛЮДИ ПО ВНЕШНОСТИ (Re-ID). BoT-SORT при пропадании человека (перекрытие, столб, автобус, обход остановки) заводит новый номер.
После трекинга ВСЕ треки видео объединяются в людей по эмбеддингам внешности (те же, что считает трекер — без лишнего
прогона; берутся кадры без обрезки краем и без перекрытия другим человеком, запасные — если таких мало):
  • у каждого трека галерея эмбеддингов (до 2*--link-k кадров равномерно по времени); сходство двух треков — среднее трёх
    лучших пар кадров;
  • запреты: треки, одновременно видимые в разных местах, — РАЗНЫЕ люди (запрет переносится на всё, что в них объединено);
    за короткий пропуск (<= --link-hidden с) человек не мог уйти дальше --link-dist0 + --link-speed * пропуск (в ростах);
    пропуск не длиннее --link-gap с;
  • порог сходства оценивается по самому видео: сходство одновременных треков (точно разные люди) показывает, насколько
    «похожи» разные люди на этой камере; порог = --link-neg-pct процентиль этих сходств + --link-neg-gap (а если есть пары
    обрывков подряд на одном месте — не выше середины между ними и «разными людьми»). Вручную: --link-sim, сдвиг: --link-slack;
  • объединение по средней связи, самые похожие первыми; если рядом столь же похожий кандидат, который не может быть тем же
    человеком, пара пропускается (неоднозначно, --link-margin).
Объединённые треки получают общий номер. Решения по парам — в links.csv, разбор конкретной пары — --link-explain A,B,
номера всех треков на превью — --preview-ids. Отключить: --no-link. Ограничение: два разных человека в одинаковой одежде,
которые никогда не были в кадре одновременно, по внешности не различимы.

Зоны: zones.json {"<ключ>": {"size": [W, H], "zones": [{"type": "ad", "points": [[x, y], ...]}]}}. Ключ — имя камеры,
имя видео, либо задаётся --zones-key; если в файле одна запись, берётся она. Тип "stop" игнорируется.
Без зон реклама не отсеивается.

ЗАПУСК:
    python scripts/test_clip/botreid_zones.py --input $V1 --out zones_v1 --zones scripts/test_clip/zones.json $COMMON

Выход в <out>/<видео>/:
  visits.csv           считаемые визиты: номер, класс, с и по (время), секунд в кадре, доля «стоит», площадь рамки, откуда
                       пришёл, чем закончилось, причина
  tracks_zone.csv      ВСЕ треки с категорией и причиной — по нему проверяйте спорное
  occupancy.csv        по 15 минутам (считается из визитов) и строка ВСЕГО: ждут (среднее/медиана/макс), пришли ждать, сели сразу,
                       вышли из автобуса, сели в автобус, ушли
  links.csv            проверенные пары треков: сходство, пропуск, решение (+ треки без эмбеддингов)
  zone_stats.txt       сводка по всему видео, перцентили (площадь рамки, скорость, доля внутри зоны) — по ним подбирать пороги
  preview.mp4          зелёный — ждёт, розовый — сел сразу, голубой — вышел из автобуса, красный — реклама, серый — остальные
  zones_check.jpg      первый кадр с зонами
  detections_raw.csv   как у 07 (+ zone, inside, category). label: person — считаемые, ad — реклама, person_out — остальные, bus
  report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".m4v", ".ts")
PERSON_LABELS = {"person", "человек", "люди", "pedestrian"}
COCO_DEFAULT_LABELS = {0: "person", 5: "bus", 2: "car", 7: "truck"}
DIR_RE = re.compile(r"^(?P<prefix>.+?)_(?P<d1>\d{2}\.\d{2}\.\d{4})_(?P<t1>\d{2}\.\d{2}\.\d{2})"
                    r"-(?P<d2>\d{2}\.\d{2}\.\d{4})_(?P<t2>\d{2}\.\d{2}\.\d{2})$")
FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf",
              "/mnt/c/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"]
CAT_RU = {"far": "далеко", "ad_static": "реклама (статичен)", "ad_blink": "реклама (моргает)",
          "ad_inside": "реклама (внутри зоны)", "inbus": "водитель/пассажир", "short": "короткий", "exit": "вышел из автобуса",
          "wait": "ждал", "fast": "сел сразу", "frag": "обрыв (пропал посреди кадра)", "pass": "прошёл"}
COUNTED = ("wait", "fast", "exit")


# ---------------------------------------------------------------- имена и время
def camera_of(stem: str) -> str:
    m = DIR_RE.match(stem)
    prefix = m["prefix"] if m else stem
    m2 = re.match(r"^(.*?_кам_\d+)", prefix)
    return m2.group(1) if m2 else prefix


def cam_ids(name: str):
    n, k = re.search(r"№\s*0*(\d+)", name), re.search(r"кам_(\d+)", name)
    return (n.group(1) if n else None, k.group(1) if k else None)


def floor15(t: datetime) -> datetime:
    return t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)


def video_start(stem: str, override: str | None):
    m = DIR_RE.match(stem)
    if m:
        return datetime.strptime(f"{m['d1']} {m['t1']}", "%d.%m.%Y %H.%M.%S"), True
    if override:
        return datetime.strptime(override, "%d.%m.%Y %H:%M"), True
    return datetime(2000, 1, 1, 0, 0), False


# ---------------------------------------------------------------- зоны
def load_zones(path: Path, camera: str, size, key=None, alt=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if key is not None and key not in data:
        return None, None
    if key is None:
        for cand in (camera, alt):
            if cand and cand in data:
                key = cand
                break
    if key is None:
        want = cam_ids(camera)
        if want[0] is not None:
            for k in data:
                if cam_ids(k) == want:
                    key = k
                    break
    if key is None and len(data) == 1:
        key = next(iter(data))
    if key is None:
        return None, None
    z = data[key]
    zw, zh = (z.get("size") or size)
    sx, sy = size[0] / zw, size[1] / zh
    out = {"ad": []}
    for item in z.get("zones", []):
        if item.get("type") != "stop" and len(item.get("points", [])) >= 3:
            out["ad"].append(np.array([[p[0] * sx, p[1] * sy] for p in item["points"]], np.float32))
    return out, key


def box_in_zones(polys, box, tol: float) -> bool:
    """Середины всех четырёх сторон рамки лежат в зонах (допуск tol пикселей наружу)?"""
    import cv2
    if not polys:
        return False
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    for px, py in ((cx, y1), (cx, y2), (x1, cy), (x2, cy)):
        if not any(cv2.pointPolygonTest(p, (px, py), True) >= -tol for p in polys):
            return False
    return True


# ---------------------------------------------------------------- кадры
def iter_frames(video: Path, target_fps: float, limit: int):
    import cv2
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / target_fps)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    i, fails, n = 0, 0, 0
    while True:
        ok, frame = cap.read() if i % step == 0 else (cap.grab(), None)
        if not ok:
            if total and i >= total:
                break
            fails += 1
            if fails > 75:
                break
            i += 1
            continue
        fails = 0
        if frame is not None:
            yield i // step, frame
            n += 1
            if limit and n >= limit:
                break
        i += 1
    cap.release()
    yield None, (src_fps, step, n)


# ---------------------------------------------------------------- трекер: BoT-SORT + Re-ID (как в 07)
def torch_device(dev) -> str:
    d = str(dev).strip().lower()
    return f"cuda:{d}" if d.isdigit() else d


class Embedder:
    """Свои эмбеддинги внешности по вырезке человека (вместо yolo-reid трекера, который на этой камере слабый: AUC 0,75).
    Модели: hsv (цвет верха и низа одежды), dinov2 (facebook/dinov2-base), через «+» — сочетание (hsv+dinov2: AUC 0,93 против 0,75)."""
    def __init__(self, spec, device):
        self.parts = [x.strip() for x in spec.split("+") if x.strip()]
        self.dev = None
        self.dino = None
        if any(x.startswith("dinov2") for x in self.parts):
            import torch
            from transformers import AutoModel
            self.torch = torch
            self.dev = torch_device(device) if device not in (None, "") else ("cuda" if torch.cuda.is_available() else "cpu")
            name = next((x.split(":", 1)[1] for x in self.parts if x.startswith("dinov2:")), "facebook/dinov2-base")
            self.dino = AutoModel.from_pretrained(name).to(self.dev).eval()
        for x in self.parts:
            if x != "hsv" and not x.startswith("dinov2"):
                raise SystemExit(f"--link-emb: неизвестная модель «{x}» (можно hsv, dinov2, hsv+dinov2)")

    @staticmethod
    def _hsv(c):
        import cv2
        c = cv2.resize(c, (64, 128))
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        parts = []
        for lo, hi in ((0.10, 0.45), (0.50, 0.95)):
            h = cv2.calcHist([hsv[int(lo * 128):int(hi * 128), 8:56]], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
            parts.append(np.sqrt(h / max(h.sum(), 1e-6)))
        return np.concatenate(parts)

    def __call__(self, crops):
        import cv2
        outs = []
        for x in self.parts:
            if x == "hsv":
                e = np.array([self._hsv(c) for c in crops], np.float32)
            else:
                m = np.array([0.485, 0.456, 0.406], np.float32)
                sd = np.array([0.229, 0.224, 0.225], np.float32)
                inp = np.stack([(cv2.cvtColor(cv2.resize(c, (112, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - m) / sd
                                for c in crops]).transpose(0, 3, 1, 2)
                with self.torch.no_grad():
                    h = self.dino(pixel_values=self.torch.from_numpy(inp).to(self.dev)).last_hidden_state
                e = self.torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu().numpy()
            outs.append(e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9))
        return np.concatenate(outs, 1)       # косинус склейки = среднее косинусов частей


class BotReid:
    def __init__(self, a, fps_out: float):
        import inspect
        from types import SimpleNamespace
        import yaml
        import ultralytics
        from ultralytics.trackers.bot_sort import BOTSORT
        cfg = yaml.safe_load((Path(ultralytics.__file__).parent / "cfg" / "trackers" / "botsort.yaml")
                             .read_text(encoding="utf-8"))
        cfg.update(track_low_thresh=a.track_low, track_high_thresh=a.track_high, new_track_thresh=a.track_high,
                   gmc_method=a.gmc, with_reid=bool(a.reid_model), model=a.reid_model or "auto", device=torch_device(a.device))
        if a.appearance_thresh is not None:
            cfg["appearance_thresh"] = a.appearance_thresh
        if a.proximity_thresh is not None:
            cfg["proximity_thresh"] = a.proximity_thresh
        if "frame_rate" in inspect.signature(BOTSORT.__init__).parameters:
            cfg["track_buffer"] = max(1, int(round(a.track_buffer * 30)))
            self.tr = BOTSORT(SimpleNamespace(**cfg), frame_rate=max(1, int(round(fps_out))))
        else:
            cfg["track_buffer"] = max(1, int(round(a.track_buffer * fps_out)))
            self.tr = BOTSORT(SimpleNamespace(**cfg))
        self.cap, self.last_feats = [], []
        enc = getattr(self.tr, "encoder", None)
        self.can_capture = callable(enc) and cfg.get("model") != "auto"
        if self.can_capture:
            def spy(img, dets, _enc=enc, _cap=self.cap):
                out = _enc(img, dets)
                try:
                    for dd, ff in zip(np.asarray(dets), out):
                        if ff is not None:
                            _cap.append((np.asarray(dd[:4], np.float64), np.asarray(ff, np.float32).ravel()))
                except Exception:  # noqa: BLE001
                    pass
                return out
            self.tr.encoder = spy       # те же эмбеддинги, что считает трекер — прогон модели не дублируется
        print(f"трекинг: BoT-SORT (Re-ID: {a.reid_model or 'выключен'}), боксы — настоящие детекции "
              f"(буфер {a.track_buffer:g} с, пороги {a.track_low:g}/{a.track_high:g})")

    def update(self, img, xyxy, conf, cls):
        from ultralytics.engine.results import Boxes
        n = len(conf)
        arr = (np.concatenate([xyxy, conf[:, None], cls[:, None]], 1).astype(np.float32)
               if n else np.zeros((0, 6), np.float32))
        self.cap.clear()
        out = self.tr.update(Boxes(arr, img.shape[:2]), img)
        ids = [None] * n
        out = np.asarray(out) if out is not None else np.zeros((0, 8))
        for row in out:
            if out.shape[1] >= 8 and 0 <= int(row[7]) < n:
                ids[int(row[7])] = int(row[4])
        feats = [None] * n
        if self.cap and n:
            xywh = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2, xyxy[:, 2] - xyxy[:, 0],
                             xyxy[:, 3] - xyxy[:, 1]], 1)
            for i in range(n):
                best = min(self.cap, key=lambda c_: float(np.abs(c_[0] - xywh[i]).sum()))
                if float(np.abs(best[0] - xywh[i]).sum()) < 2.0:
                    feats[i] = best[1]
        self.last_feats = feats
        return ids


# ---------------------------------------------------------------- анализ треков (правила по порядку)
def iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def box_edge_dist(b, W, H):
    return min(b[0], b[1], W - b[2], H - b[3])


def build_buses(rows, a):
    buses = defaultdict(list)
    for (fr, tid, x1, y1, x2, y2, c, lab, zn, ins) in rows:
        if lab == "bus" and c >= a.count_conf:
            buses[fr].append((x1, y1, x2, y2))
    return buses


def bus_overlap_of(box, bs):
    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    best = 0.0
    for b in bs:
        iw = min(box[2], b[2]) - max(box[0], b[0])
        ih = min(box[3], b[3]) - max(box[1], b[1])
        if iw > 0 and ih > 0:
            best = max(best, iw * ih / area)
    return best


def end_kind_of(boxes, frames, buses, size, a):
    """Три крайних кадра трека (начало или конец) -> 'edge' (у края кадра) | 'bus' (у автобуса) | 'middle' (посреди кадра)."""
    W, H = size
    if any(box_edge_dist(b, W, H) <= a.edge_px for b in boxes):
        return "edge"
    if any(bus_overlap_of(b, buses.get(f, ())) >= a.bus_overlap for b, f in zip(boxes, frames)):
        return "bus"
    return "middle"


def _relabel(rows, parent):
    out, seen = [], {}
    for r in rows:
        if r[1] is not None and r[7] != "bus":
            if r[1] in parent:
                r = (r[0], parent[r[1]], *r[2:])
            key = (r[0], r[1])
            if key in seen:                                 # дубль в одном кадре: оставляем уверенный
                j = seen[key]
                if r[6] > out[j][6]:
                    out[j] = r
                continue
            seen[key] = len(out)
        out.append(r)
    return out


class EmbStore:
    """Галерея эмбеддингов по трекам: до 2k кадров, равномерно по времени (при переполнении каждый второй выбрасывается).
    «Чистые» кадры (не обрезаны краем, не перекрыты другим человеком) — основные, «нечистые» — запасные."""

    def __init__(self, k: int):
        self.k = k
        self.d = {}

    def merge(self, root, other):
        e2 = self.d.pop(other, None)
        if not e2:
            return
        e1 = self.d.get(root)
        if e1 is None:
            self.d[root] = e2
            return
        g = sorted(e1["g"] + e2["g"], key=lambda x: x[0])
        while len(g) > 2 * self.k:
            g = g[::2]
        e1["g"], e1["cnt"], e1["step"] = g, e1["cnt"] + e2["cnt"], max(e1["step"], e2["step"])

    def add(self, tid, f, clean, frame):
        f = np.asarray(f, np.float32).ravel()
        n = float(np.linalg.norm(f))
        if n < 1e-9:
            return
        e = self.d.setdefault(tid, {"g": [], "step": 1, "cnt": 0})
        e["cnt"] += 1
        if e["cnt"] % e["step"]:
            return
        e["g"].append((int(frame), f / n, bool(clean)))
        if len(e["g"]) > 2 * self.k:
            e["g"] = e["g"][::2]
            e["step"] *= 2


def top3(G1, G2):
    """Сходство двух галерей: среднее трёх лучших косинусов между кадрами (хотя бы одним ракурсом похожи)."""
    c = (G1 @ G2.T).ravel()
    return float(np.mean(np.sort(c)[-3:]))


def stitch_tracks(rows, store, a, fps_out, size, n_fr):
    """Склейка по месту и времени: A кончился посреди кадра, B начался посреди кадра рядом и вскоре -> один человек.
    -> (rows, {корень: [номера]}, пары, заметки)"""
    per, by_fr = defaultdict(list), defaultdict(list)
    for r in rows:
        if r[1] is not None and r[7] != "bus":
            per[r[1]].append(r)
            by_fr[r[0]].append((r[1], r[2:6]))
    buses = build_buses(rows, a)
    tol = max(1, int(round(a.edge_sec * fps_out)))
    T = {}
    for tid, rs in per.items():
        rs.sort(key=lambda r: r[0])
        bx = [r[2:6] for r in rs]
        fs, fe = [r[0] for r in rs[:3]], [r[0] for r in rs[-3:]]
        T[tid] = {"t0": rs[0][0], "t1": rs[-1][0], "bs": bx[:3], "be": bx[-3:], "h": float(np.median([b[3] - b[1] for b in bx])),
                  "box": {r[0]: r[2:6] for r in rs},
                  "sk": "video" if rs[0][0] <= tol else end_kind_of(bx[:3], fs, buses, size, a),
                  "ek": "video" if rs[-1][0] >= n_fr - 1 - tol else end_kind_of(bx[-3:], fe, buses, size, a)}
    foot = lambda b: ((b[0] + b[2]) / 2, b[3])  # noqa: E731
    starts = sorted((t for t, v in T.items() if v["sk"] == "middle"), key=lambda t: T[t]["t0"])
    gap_max = a.stitch_gap * fps_out
    cands = []
    for ta, A in T.items():
        if A["ek"] != "middle":
            continue
        fa = foot(A["be"][-1])
        for tb in starts:
            B = T[tb]
            if tb == ta or B["t0"] <= A["t0"]:
                continue
            if B["t0"] > A["t1"] + gap_max:
                break
            gap = B["t0"] - A["t1"]
            if gap <= 0 and len(set(A["box"]) & set(B["box"])) > a.link_overlap_sec * fps_out:
                continue
            fb = foot(B["bs"][0])
            hbar = max(0.5 * (A["h"] + B["h"]), 1.0)
            dist = float(np.hypot(fa[0] - fb[0], fa[1] - fb[1]) / hbar)
            if dist > a.stitch_dist:
                continue
            blocked = False                             # за время пропуска на этом месте стоял кто-то ещё -> не уверены
            for f in range(A["t1"], B["t0"] + 1):
                for tc, bc in by_fr.get(f, ()):
                    if tc in (ta, tb):
                        continue
                    fc = foot(bc)
                    if (np.hypot(fc[0] - fa[0], fc[1] - fa[1]) / hbar <= a.stitch_dist
                            or np.hypot(fc[0] - fb[0], fc[1] - fb[1]) / hbar <= a.stitch_dist
                            or iou(bc, A["be"][-1]) >= 0.3 or iou(bc, B["bs"][0]) >= 0.3):
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                continue
            ea, eb = store.d.get(ta), store.d.get(tb)
            sim = None
            if ea and eb and ea["g"] and eb["g"]:
                sim = top3(np.array([x[1] for x in ea["g"]]), np.array([x[1] for x in eb["g"]]))
                if sim < a.stitch_veto:
                    continue                            # на том же месте, но выглядит иначе — другой человек
            cands.append((dist, ta, tb, sim, max(gap, 0) / fps_out))
    byA, byB = defaultdict(list), defaultdict(list)
    for c in cands:
        byA[c[1]].append(c[0])
        byB[c[2]].append(c[0])

    def clear(lst, d_):
        srt = sorted(lst)
        return d_ <= srt[0] and (len(srt) == 1 or srt[1] >= 1.5 * d_ + 1e-9)

    used_a, used_b, links = set(), set(), []
    for c in sorted(cands):
        d_, ta, tb = c[0], c[1], c[2]
        if ta in used_a or tb in used_b or not (clear(byA[ta], d_) and clear(byB[tb], d_)):
            continue
        used_a.add(ta)
        used_b.add(tb)
        links.append(c)
    parent = {}

    def root(t):
        while t in parent:
            t = parent[t]
        return t

    for c in sorted(links, key=lambda c_: T[c_[1]]["t0"]):
        parent[c[2]] = root(c[1])
    chains = defaultdict(list)
    for t in T:
        chains[root(t)].append(t)
    chains = {k: sorted(v, key=lambda t: T[t]["t0"]) for k, v in chains.items() if len(v) > 1}
    for t, r_ in parent.items():
        store.merge(root(t), t)
    pairs = [[c[1], c[2], c[4], 0.0 if c[3] is None else c[3], c[0], "склеены по месту"] for c in links]
    notes = [f"склейка по месту и времени: {len(links)} пар (кандидатов {len(cands)})"]
    return _relabel(rows, {t: root(t) for t in parent}), chains, pairs, notes


def link_tracks(rows, store, a, fps_out):
    """Все обрывки треков -> люди: кластеризация по эмбеддингам с запретами и порогом, оцененным по самому видео.
    -> (rows с общими номерами, {корень: [номера]}, проверенные пары, заметки)."""
    per = defaultdict(list)
    for r in rows:
        if r[1] is not None and r[7] != "bus":
            per[r[1]].append(r)
    T, skipped = {}, {}
    for tid, rs in per.items():
        e = store.d.get(tid)
        if e is None or not e["g"]:
            skipped[tid] = "нет ни одного кадра с эмбеддингом (рамка мала или уверенность низкая)"
            continue
        clean = [x for x in e["g"] if x[2]]
        items, dirty = (clean, False) if len(clean) >= a.link_min_feats else (e["g"], True)
        rs.sort(key=lambda r: r[0])
        bx = np.array([r[2:6] for r in rs], float)
        kk = min(5, len(rs))
        T[tid] = {"t0": rs[0][0], "t1": rs[-1][0], "b0": np.median(bx[:kk], 0), "b1": np.median(bx[-kk:], 0),
                  "box": {r[0]: r[2:6] for r in rs}, "h": float(np.median(bx[:, 3] - bx[:, 1])), "dirty": dirty,
                  "G": np.array([x[1] for x in items]), "fr": [x[0] for x in items], "w": float(min(len(items), 2 * a.link_k)),
                  "n_clean": len(clean), "n_all": len(e["g"])}
    ids = sorted(T, key=lambda t: T[t]["t0"])
    n = len(ids)
    notes = []
    if n < 2:
        return rows, {}, [[t, "", 0.0, 0.0, 0.0, f"трек {t} не участвует: {w}"] for t, w in skipped.items()], notes
    gap_max = a.link_gap * fps_out
    hard = np.zeros((n, n), bool)               # точно разные люди
    ev = np.zeros((n, n), bool)                 # пара оценивается по внешности
    S = np.full((n, n), -np.inf, np.float32)
    why_hard, neg_pairs, near = {}, [], {}
    pen = a.link_dirty_penalty
    for i in range(n):
        A = T[ids[i]]
        for j in range(i + 1, n):
            B = T[ids[j]]
            if B["t0"] > A["t1"] + gap_max:
                break
            gap = B["t0"] - A["t1"]
            if B["t1"] <= A["t1"]:                                   # B целиком внутри жизни A
                hard[i, j] = hard[j, i] = True
                why_hard[(i, j)] = "одновременно в кадре — разные люди"
                if not A["dirty"] and not B["dirty"]:
                    neg_pairs.append((i, j))
                continue
            if gap <= 0:
                common = set(A["box"]) & set(B["box"])
                if len(common) > a.link_overlap_sec * fps_out:
                    ious = [iou(A["box"][f], B["box"][f]) for f in common]
                    if float(np.mean(ious)) < 0.5:
                        hard[i, j] = hard[j, i] = True
                        why_hard[(i, j)] = "одновременно в кадре — разные люди"
                        if not A["dirty"] and not B["dirty"]:
                            neg_pairs.append((i, j))
                        continue
            gs = max(gap, 0) / fps_out
            if gs <= a.link_hidden:                                  # недалеко и недавно: не мог «телепортироваться»
                fa, fb = ((A["b1"][0] + A["b1"][2]) / 2, A["b1"][3]), ((B["b0"][0] + B["b0"][2]) / 2, B["b0"][3])
                dist = float(np.hypot(fa[0] - fb[0], fa[1] - fb[1]) / max(0.5 * (A["h"] + B["h"]), 1.0))
                lim = a.link_dist0 + a.link_speed * gs
                near[(i, j)] = (gs, dist)
                if dist > lim:
                    hard[i, j] = hard[j, i] = True
                    why_hard[(i, j)] = f"не успел: {dist:.1f} роста за {gs:.1f} с (допуск {lim:.1f})"
                    continue
            ev[i, j] = ev[j, i] = True
            S[i, j] = S[j, i] = top3(A["G"], B["G"]) - (pen if (A["dirty"] or B["dirty"]) else 0.0)
    # --- порог по самому видео. Надёжно известно одно: одновременные треки — РАЗНЫЕ люди, их сходство показывает, насколько
    # «похожи» разные люди на этой камере. «Один человек» берём из пар обрывков, которые почти наверняка один человек
    # (подряд, на том же месте, без других кандидатов: смена номера трекером) — там видна разница ракурса и освещения.
    neg = [top3(T[ids[i]]["G"], T[ids[j]]["G"]) for i, j in neg_pairs[:5000]]
    close = {k: v for k, v in near.items() if v[0] <= 1.5 and v[1] <= 0.5 and ev[k]}
    cnt = Counter()
    for (i, j) in close:
        cnt[i] += 1
        cnt[j] += 1
    pos = [float(S[i, j]) for (i, j) in close if cnt[i] == 1 and cnt[j] == 1]
    inner = []
    for t in ids:                               # справочно: начало и конец одного трека (обычно выше, чем между обрывками)
        Tt = T[t]
        m = len(Tt["fr"])
        if Tt["dirty"] or m < 6 or (Tt["fr"][-1] - Tt["fr"][0]) < 4 * fps_out:
            continue
        th = max(3, m // 3)
        inner.append(top3(Tt["G"][:th], Tt["G"][-th:]))
    if a.link_sim is not None:
        thr = a.link_sim
        notes.append(f"порог склейки {thr:.2f} (задан --link-sim)")
    elif len(neg) >= 10:
        n95 = float(np.percentile(neg, a.link_neg_pct))
        thr, how = n95 + a.link_neg_gap, f"{a.link_neg_pct:g}% «разных людей» {n95:.2f} + {a.link_neg_gap:g}"
        if len(pos) >= 5:
            p10 = float(np.percentile(pos, a.link_pos_pct))
            if p10 > n95:
                thr, how = min(thr, (n95 + p10) / 2), f"между «разными людьми» ({n95:.2f}) и обрывками подряд ({p10:.2f})"
            else:
                how += f"; ВНИМАНИЕ: обрывки подряд ({len(pos)} пар) местами похожи меньше ({p10:.2f}) — внешность плохо различает людей"
        thr = float(np.clip(thr - a.link_slack, 0.3, 0.95))
        notes.append(f"порог склейки {thr:.2f} (по видео: {how}); разные люди (одновременные): {len(neg)} пар, медиана {np.median(neg):.2f}; "
                     f"обрывки подряд: {len(pos)} пар" + (f", медиана {np.median(pos):.2f}" if pos else "")
                     + (f"; внутри одного трека (справка): медиана {np.median(inner):.2f}" if inner else ""))
    else:
        thr = 0.65
        notes.append(f"порог склейки {thr:.2f} (запасной: мало одновременных пар для оценки — {len(neg)}; задайте --link-sim)")
    # --- кластеризация: средняя связь, по весам, запреты распространяются на кластеры
    W = np.array([T[t]["w"] for t in ids], np.float64)
    WW = np.where(ev, np.outer(W, W), 0.0)
    SS = np.where(ev, np.where(ev, S, 0.0).astype(np.float64) * WW, 0.0)
    CC = hard.astype(np.int32)
    active = np.ones(n, bool)
    block = np.zeros((n, n), bool)
    members = {i: [i] for i in range(n)}

    def row(i):
        ok = (WW[i] > 0) & (CC[i] == 0) & active & ~block[i]
        ok[i] = False
        return np.where(ok, SS[i] / np.where(WW[i] > 0, WW[i], 1.0), -np.inf)

    M = np.full((n, n), -np.inf)
    for i in range(n):
        M[i] = row(i)
    amb = {}
    while True:
        i, j = divmod(int(M.argmax()), n)
        sv = M[i, j]
        if not np.isfinite(sv) or sv < thr:
            break
        # неоднозначно, только если рядом столь же похожий кандидат, который НЕ может быть тем же человеком, что и другая сторона
        # пары (одновременно в кадре); похожие обрывки, которые сами могут слиться в одного человека, не мешают
        mi = np.where(CC[j] > 0, M[i], -np.inf)
        mj = np.where(CC[i] > 0, M[j], -np.inf)
        mi[j] = -np.inf
        mj[i] = -np.inf
        other = max(float(mi.max()), float(mj.max()))
        if other >= thr and other >= sv - a.link_margin:             # неоднозначно: рядом столь же похожий кандидат
            block[i, j] = block[j, i] = True
            amb[(min(i, j), max(i, j))] = other
            M[i, j] = M[j, i] = -np.inf
            continue
        members[i] += members.pop(j)
        SS[i] += SS[j]; SS[:, i] = SS[i]
        WW[i] += WW[j]; WW[:, i] = WW[i]
        CC[i] += CC[j]; CC[:, i] = CC[i]
        block[i] |= block[j]; block[:, i] = block[i]
        active[j] = False
        M[j, :] = -np.inf
        M[:, j] = -np.inf
        M[i] = row(i)
        M[:, i] = M[i]
    cluster_of = {}
    for ci, mem in members.items():
        for m in mem:
            cluster_of[m] = ci
    # --- таблица пар
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if not ev[i, j] and not hard[i, j]:
                continue
            ta, tb = ids[i], ids[j]
            gs = (T[tb]["t0"] - T[ta]["t1"]) / fps_out
            if hard[i, j]:
                if cluster_of[i] == cluster_of[j]:
                    why = "?"
                else:
                    continue                                         # запрещённые пары в таблицу не пишем (их тысячи)
            elif cluster_of[i] == cluster_of[j]:
                why = "один человек"
            elif (i, j) in amb:
                why = f"не объединены: неоднозначно (другой кандидат {amb[(i, j)]:.2f})"
            elif S[i, j] >= thr:
                why = "не объединены: похожи, но запрет (одновременно в кадре с кем-то из его обрывков) или неоднозначность"
            else:
                why = f"сходство {S[i, j]:.2f} < порога {thr:.2f}"
            pairs.append([ta, tb, gs, float(S[i, j]), 0.0, why])
    # --- разбор конкретных пар по просьбе (--link-explain A,B)
    idx = {t: k for k, t in enumerate(ids)}
    for spec_ in (a.link_explain or []):
        try:
            x, y = (int(v) for v in spec_.replace(";", ",").split(","))
        except ValueError:
            continue
        print(f"  [link-explain {x} и {y}]")
        for t in (x, y):
            if t not in per:
                print(f"    трека {t} нет среди людей")
            elif t in skipped:
                print(f"    трек {t}: {skipped[t]}")
            else:
                print(f"    трек {t}: кадры {T[t]['t0']}..{T[t]['t1']}, эмбеддингов в галерее: чистых {T[t]['n_clean']}, всего {T[t]['n_all']}"
                      f"{' — чистых мало, беру все (нечистые)' if T[t]['dirty'] else ''}")
        if x in idx and y in idx:
            i, j = sorted((idx[x], idx[y]))
            if cluster_of[i] == cluster_of[j]:
                print(f"    итог: ОДИН ЧЕЛОВЕК (кластер из треков {[ids[m] for m in sorted(members[cluster_of[i]])]})")
            else:
                print(f"    итог: разные люди; порог {thr:.2f}")
                if hard[i, j]:
                    print(f"    запрет: {why_hard.get((i, j), 'запрет через другие обрывки кластеров (одновременно в кадре)')}")
                elif ev[i, j]:
                    print(f"    сходство треков {S[i, j]:.2f} (порог {thr:.2f}){' — выше порога, но неоднозначно/запрет кластеров' if S[i, j] >= thr else ''}")
                    if (i, j) in amb:
                        print(f"    неоднозначно: есть другой кандидат со сходством {amb[(i, j)]:.2f} (разрыв меньше --link-margin {a.link_margin:g})")
                else:
                    gs = (T[ids[j]]["t0"] - T[ids[i]]["t1"]) / fps_out
                    print(f"    пара не оценивалась: пропуск {gs:.0f} с > --link-gap {a.link_gap:g}")
                if not hard[i, j]:
                    print(f"    запреты на кластерах: {'есть — в кластере одного из них есть одновременно видимый с другим' if CC[cluster_of[i], cluster_of[j]] else 'нет'}")
    # --- итог
    parent = {}
    chains = {}
    for ci, mem in members.items():
        if len(mem) > 1:
            tids = sorted((ids[m] for m in mem), key=lambda t: T[t]["t0"])
            chains[tids[0]] = tids
            for t in tids[1:]:
                parent[t] = tids[0]
    out = _relabel(rows, parent)
    pairs.sort(key=lambda c: -c[3])
    for t, w in skipped.items():
        pairs.append([t, "", 0.0, 0.0, 0.0, f"трек {t} не участвует: {w}"])
    return out, chains, pairs[:3000], notes


def link_global(rows, store, a, fps_out, size, n_fr):
    """Люди как цепочки треков: ГЛОБАЛЬНОЕ назначение «кто следующий». Каждый трек (кроме рекламы) получает не более одного
    следующего и не более одного предыдущего; цепочки идут строго во времени, поэтому одновременно видимые люди склеиться не
    могут. Цена связи A->B = расстояние между концом A и началом B (в ростах) + штраф за пропуск + разница размера рамки
    + (если оценилось по видео) вклад внешности; связь берётся, только если цена < --link-u. Назначение оптимально сразу для
    всех пар, а не «жадно» по одной.  -> (rows, {корень: [номера]}, пары, заметки)"""
    from scipy.optimize import linear_sum_assignment
    per = defaultdict(list)
    for r in rows:
        if r[1] is not None and r[7] != "bus" and r[6] >= a.count_conf and (r[4] - r[2]) * (r[5] - r[3]) >= a.min_area:
            per[r[1]].append(r)
    have_ad = any(r[9] >= 0.5 for r in rows)
    N, skipped, n_ad = {}, {}, 0
    for tid, rs in per.items():
        if len(rs) < a.link_min_frames:
            continue
        rs.sort(key=lambda r: r[0])
        if have_ad:
            ins = np.array([r[9] >= 0.5 for r in rs])
            out_run, j = 0.0, 0
            while j < len(rs):
                if ins[j]:
                    j += 1
                    continue
                e = j
                while e + 1 < len(rs) and not ins[e + 1]:
                    e += 1
                out_run = max(out_run, (rs[e][0] - rs[j][0] + 1) / fps_out)
                j = e + 1
            if not a.link_keep_ad and ins.mean() >= a.ad_frames and out_run < a.ad_leave_sec:
                n_ad += 1
                continue                                       # реклама — не человек, в цепочки не берём
        bx = np.array([r[2:6] for r in rs], float)
        c = np.stack([(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2], 1)
        k = min(3, len(rs))
        e = store.d.get(tid) if store is not None else None
        G, dirty = None, False
        if e and e["g"]:
            cl = [x for x in e["g"] if x[2]]
            items, dirty = (cl, False) if len(cl) >= a.link_min_feats else (e["g"], True)
            G = np.array([x[1] for x in items])
        N[tid] = {"t0": rs[0][0], "t1": rs[-1][0], "c0": np.median(c[:k], 0), "c1": np.median(c[-k:], 0),
                  "h": float(np.median(bx[:, 3] - bx[:, 1])), "fr": {r[0] for r in rs}, "G": G, "dirty": dirty,
                  "box": {r[0]: r[2:6] for r in rs}}
    byf = defaultdict(list)                                       # кадр -> рамки всех людей (для оценки перекрытия)
    for r in rows:
        if r[7] != "bus" and r[1] is not None:
            byf[r[0]].append((r[1], r[2:6]))

    def occl_at(tid, fr):
        b = N[tid]["box"][fr]
        ar = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
        m = 0.0
        for t2, o in byf.get(fr, ()):
            if t2 != tid:
                m = max(m, max(0.0, min(b[2], o[2]) - max(b[0], o[0])) * max(0.0, min(b[3], o[3]) - max(b[1], o[1])) / ar)
        return m
    busf = defaultdict(list)
    for r in rows:
        if r[7] == "bus":
            busf[r[0]].append(r[2:6])
    t_first = min((r[0] for r in rows), default=0)
    W_, H_ = size
    for tid, v in N.items():                                      # законный ли вход: начало видео / автобус / реальный приход с края
        fs = sorted(v["fr"])
        b0 = v["box"][fs[0]]
        v["at_edge"] = box_edge_dist(b0, W_, H_) <= a.edge_px
        near_bus = bool(busf.get(fs[0])) and bus_overlap_of(b0, busf[fs[0]]) >= a.bus_overlap
        hz = max(v["h"], 1.0)
        later = [f for f in fs if f >= fs[0] + a.entry_sec * fps_out]
        moved = 0.0
        if later:
            bl = v["box"][later[0]]
            moved = float(np.hypot((b0[0] + b0[2]) / 2 - (bl[0] + bl[2]) / 2, (b0[1] + b0[3]) / 2 - (bl[1] + bl[3]) / 2) / hz)
        v["entry"] = (fs[0] - t_first <= a.edge_sec * fps_out) or near_bus or (v["at_edge"] and moved >= a.entry_move)
        v["entry_why"] = ("начало видео" if fs[0] - t_first <= a.edge_sec * fps_out else "автобус" if near_bus
                          else "пришёл с края" if v["at_edge"] and moved >= a.entry_move
                          else "у края, но стоит на месте" if v["at_edge"] else "посреди кадра")
    for tid, v in N.items():
        fs = sorted(v["fr"])
        v["occ_end"] = float(np.mean([occl_at(tid, f) for f in fs[-3:]]))
        v["occ_start"] = float(np.mean([occl_at(tid, f) for f in fs[:3]]))
    ids = sorted(N, key=lambda t: N[t]["t0"])
    n = len(ids)
    notes = [f"глобальная склейка: треков-кандидатов {n} (реклама {n_ad} исключена)"]
    if n < 2:
        return rows, {}, [], notes
    gap_max = a.link_gap * fps_out
    pair = {}                                                    # (i, j) -> (gap_с, dist, size_term, sim | None)
    conc = []                                                    # одновременные, разнесённые в кадре: точно разные люди
    for i in range(n):
        A = N[ids[i]]
        for j in range(i + 1, n):
            B = N[ids[j]]
            if B["t0"] > A["t1"] + gap_max:
                break
            hb = max(0.5 * (A["h"] + B["h"]), 1.0)
            if B["t0"] > A["t1"]:
                gs = (B["t0"] - A["t1"]) / fps_out
                dist = float(np.hypot(*(A["c1"] - B["c0"])) / hb)
                if A["occ_end"] >= a.link_occl:                  # A скрылся ПОД перекрытием: человек остался за соседом -> позиция неточна
                    dist *= a.link_occl_relax
                pair[(i, j)] = (gs, dist, abs(float(np.log(max(A["h"], 1.0) / max(B["h"], 1.0)))),
                                top3(A["G"], B["G"]) if A["G"] is not None and B["G"] is not None else None)
            else:
                common = A["fr"] & B["fr"]
                if len(common) >= 3 and A["G"] is not None and B["G"] is not None:
                    d_ = float(np.median([np.hypot((A["box"][f][0] + A["box"][f][2]) / 2 - (B["box"][f][0] + B["box"][f][2]) / 2,
                                                   (A["box"][f][1] + A["box"][f][3]) / 2 - (B["box"][f][1] + B["box"][f][3]) / 2)
                                          for f in common]) / hb)
                    if d_ > 0.5 and all(iou(A["box"][f], B["box"][f]) == 0.0 for f in common):
                        conc.append((i, j))

    thr = [a.link_u if N[t]["entry"] else a.link_u_orphan for t in ids]   # «сирота» (возник не у входа) приклеивается охотнее
    n_orph = sum(1 for t in ids if not N[t]["entry"])
    notes.append(f"законных входов (начало видео / автобус / приход с края) {n - n_orph}, «сирот» (возникли посреди кадра или стоят у края) {n_orph}: "
                 f"порог цены для них {a.link_u_orphan:g} вместо {a.link_u:g}")

    def assign(cost_of):
        BIG = 1e6
        C = np.full((n, n), BIG, float)
        for (i, j), v in pair.items():
            c = cost_of(v)
            if c < thr[j]:
                C[i, j] = c
        r_, c_ = linear_sum_assignment(C)
        return [(i, j, C[i, j]) for i, j in zip(r_, c_) if C[i, j] < BIG]

    geo = lambda v: v[1] + a.link_wt * v[0] + a.link_ws * v[2]  # noqa: E731
    app_cost = None
    # --- внешность как вклад в цену: «один человек» — надёжные пары подряд на одном месте, «разные» — одновременные в разных местах
    base = assign(geo)
    pos = [pair[(i, j)][3] for i, j, c in base
           if pair[(i, j)][3] is not None and pair[(i, j)][1] <= a.link_conf_dist and pair[(i, j)][0] <= a.link_conf_gap]
    neg = [top3(N[ids[i]]["G"], N[ids[j]]["G"]) for i, j in conc[:3000]]
    if a.link_wa > 0 and len(pos) >= 8 and len(neg) >= 30:
        mp, sp, mn, sn = np.mean(pos), max(np.std(pos), 0.05), np.mean(neg), max(np.std(neg), 0.05)

        def llr(sv):
            return float(np.clip(-0.5 * ((sv - mp) / sp) ** 2 - np.log(sp) + 0.5 * ((sv - mn) / sn) ** 2 + np.log(sn),
                                 -a.link_llr_clip, a.link_llr_clip))
        app_cost = lambda sv: -a.link_wa * llr(sv) / a.link_llr_clip  # noqa: E731
        notes.append(f"внешность: «один человек» (надёжные пары подряд, {len(pos)}) среднее {mp:.2f}±{sp:.2f}; «разные люди» "
                     f"(одновременные, {len(neg)} пар) среднее {mn:.2f}±{sn:.2f}; вклад в цену до ±{a.link_wa:g}"
                     + ("" if mp - mn > 0.15 else " — РАЗЛИЧИЕ МАЛО, внешность почти не помогает"))
    else:
        notes.append(f"внешность в цене не используется: надёжных пар подряд {len(pos)} (нужно >= 8), одновременных разных {len(neg)} "
                     f"(нужно >= 30), либо нет эмбеддингов")

    def total(v):
        c = geo(v)
        if app_cost is not None and v[3] is not None:
            c += app_cost(v[3]) + (a.link_dirty_penalty if False else 0.0)
        return c

    links = assign(total)
    nxt = {ids[i]: ids[j] for i, j, c in links}
    prv = {v: k for k, v in nxt.items()}
    chains, parent = {}, {}
    for t in ids:
        if t in prv:
            continue
        ch = [t]
        while ch[-1] in nxt:
            ch.append(nxt[ch[-1]])
        if len(ch) > 1:
            chains[t] = ch
            for u in ch[1:]:
                parent[u] = t
    pairs = [[ids[i], ids[j], pair[(i, j)][0], (pair[(i, j)][3] or 0.0), pair[(i, j)][1],
              f"склеены: цена {c:.2f} (место {geo(pair[(i, j)]):.2f}" + (f", внешность {app_cost(pair[(i, j)][3]):+.2f}" if app_cost and pair[(i, j)][3] is not None else "") + ")"]
             for i, j, c in links]
    chosen = {(i, j) for i, j, c in links}
    cand = sorted(((total(v), i, j) for (i, j), v in pair.items() if (i, j) not in chosen and total(v) < 1.5 * thr[j]),
                  key=lambda x: x[0])[:2000]
    for c, i, j in cand:
        v = pair[(i, j)]
        pairs.append([ids[i], ids[j], v[0], (v[3] or 0.0), v[1],
                      f"не склеены: цена {c:.2f}" + (" ≥ порога" if c >= thr[j] else " (но один из них занят другой связью)")])
    n_chain = n - len(parent)
    notes.append(f"связей {len(links)}; людей-цепочек {n_chain} из {n} треков (порог цены --link-u {a.link_u:g}, пропуск до {a.link_gap:g} с)")
    # --- разбор конкретных пар (--link-explain A,B)
    idx = {t: k for k, t in enumerate(ids)}
    root_of = lambda t: parent.get(t, t)  # noqa: E731
    for spec_ in (a.link_explain or []):
        try:
            x, y = (int(v) for v in spec_.replace(";", ",").split(","))
        except ValueError:
            continue
        print(f"  [link-explain {x} и {y}]")
        for t in (x, y):
            if t not in N:
                print(f"    трек {t}: не участвует (реклама, мало кадров, мал/неуверен или нет такого номера)")
            else:
                print(f"    трек {t}: кадры {N[t]['t0']}..{N[t]['t1']}, эмбеддинг: {'нет' if N[t]['G'] is None else str(len(N[t]['G'])) + ' кадров'}")
        if x in idx and y in idx:
            i, j = sorted((idx[x], idx[y]))
            if root_of(ids[i]) == root_of(ids[j]):
                print(f"    итог: ОДИН ЧЕЛОВЕК, цепочка {chains.get(root_of(ids[i]))}")
            else:
                print("    итог: разные люди")
                v = pair.get((i, j))
                if v is None:
                    print("    пара не оценивалась: второй не начинается после конца первого (одновременны) или пропуск больше --link-gap")
                else:
                    print(f"    пропуск {v[0]:.0f} с, расстояние {v[1]:.2f} роста, разница размера {v[2]:.2f}, сходство внешности "
                          f"{'—' if v[3] is None else format(v[3], '.2f')}; цена {total(v):.2f} (порог {a.link_u:g})")
    return _relabel(rows, parent), chains, pairs[:3000], notes


def classify_tracks(rows, a, fps_out, n_fr, have_ad, size):
    """rows: (frame, tid, x1,y1,x2,y2, conf, lab, zone, inside). -> {tid: info}."""
    buses = defaultdict(list)
    series = defaultdict(list)
    for (fr, tid, x1, y1, x2, y2, c, lab, zn, ins) in rows:
        if lab == "bus" and c >= a.count_conf:
            buses[fr].append((x1, y1, x2, y2))
        elif tid is not None and lab != "bus" and c >= a.count_conf and (x2 - x1) * (y2 - y1) >= a.min_area:
            series[tid].append((fr, (x1, y1, x2, y2), ins))
    seen = {r[1] for r in rows if r[1] is not None and r[7] != "bus"}
    info = {t: {"cat": "far", "why": "ни одного кадра с площадью рамки >= --min-area и уверенностью >= --count-conf",
                "first": None, "last": None, "frames": 0, "sec": 0.0, "stand_share": 0.0, "speed": float("nan"),
                "inside": 0.0, "area": 0.0, "in_bus": 0.0, "boards": False, "exits": False, "from_start": False,
                "to_end": False, "start_kind": "", "end_kind": "", "left_zone": False, "sk": "", "ek": ""} for t in seen}
    half = max(1, int(round(0.75 * fps_out)))
    tol = max(1, int(round(a.edge_sec * fps_out)))
    kk0 = max(3, int(round(a.bus_edge_sec * fps_out)))
    cand = {}
    for tid, pts in series.items():
        pts.sort(key=lambda p: p[0])
        fr = np.array([p[0] for p in pts])
        bx = np.array([p[1] for p in pts], float)
        fx, fy = (bx[:, 0] + bx[:, 2]) / 2, bx[:, 3]
        hh = bx[:, 3] - bx[:, 1]
        v = info[tid]
        span = (fr[-1] - fr[0] + 1) / fps_out
        v.update(first=int(fr[0]), last=int(fr[-1]), frames=len(pts), sec=len(pts) / fps_out, _span=span,
                 from_start=bool(fr[0] <= tol), to_end=bool(fr[-1] >= n_fr - 1 - tol))
        ins_a = np.array([p[2] >= 0.5 for p in pts])
        v["inside"] = float(ins_a.mean())
        out_run, j = 0.0, 0                      # самый долгий непрерывный кусок трека вне зоны, секунд
        while j < len(pts):
            if ins_a[j]:
                j += 1
                continue
            e = j
            while e + 1 < len(pts) and not ins_a[e + 1]:
                e += 1
            out_run = max(out_run, (fr[e] - fr[j] + 1) / fps_out)
            j = e + 1
        v["left_zone"] = bool(have_ad and v["inside"] > 0 and out_run >= a.ad_leave_sec)
        v["area"] = float(np.median((bx[:, 2] - bx[:, 0]) * hh))
        # скорость ног (окно ~1.5 с) и доля «стоит»
        speeds = []
        for j in range(len(pts)):
            k = int(np.searchsorted(fr, fr[j] - half, "left"))
            m = int(np.searchsorted(fr, fr[j] + half, "right")) - 1
            if fr[m] > fr[k]:
                speeds.append(float(np.hypot(fx[m] - fx[k], fy[m] - fy[k]) / (0.5 * (hh[m] + hh[k])) / ((fr[m] - fr[k]) / fps_out)))
        v["stand_share"] = sum(s_ < a.walk_speed for s_ in speeds) / len(speeds) if speeds else 0.0
        v["speed"] = float(np.median(speeds)) if speeds else float("nan")
        # автобус: какая доля площади человека внутри рамки автобуса, в начале и в конце трека
        ov = np.zeros(len(pts))
        for j, p in enumerate(pts):
            b0 = p[1]
            area = max(1.0, (b0[2] - b0[0]) * (b0[3] - b0[1]))
            for b in buses.get(int(fr[j]), ()):
                iw = min(b0[2], b[2]) - max(b0[0], b[0])
                ih = min(b0[3], b[3]) - max(b0[1], b[1])
                if iw > 0 and ih > 0:
                    ov[j] = max(ov[j], iw * ih / area)
        kk = min(len(pts), kk0)
        head, tail = float(np.median(ov[:kk])), float(np.median(ov[-kk:]))
        v["in_bus"] = float(np.mean(ov >= a.in_bus_overlap))
        v["_head_in"] = head >= a.in_bus_overlap
        v["boards"] = (not v["_head_in"]) and tail >= a.in_bus_overlap
        v["exits"] = v["_head_in"] and tail < a.bus_overlap
        v["sk"] = "video" if v["from_start"] else end_kind_of([p[1] for p in pts[:3]], [int(p[0]) for p in pts[:3]], buses, size, a)
        v["ek"] = "video" if v["to_end"] else end_kind_of([p[1] for p in pts[-3:]], [int(p[0]) for p in pts[-3:]], buses, size, a)
        # --- правило 2: кандидат в рекламу (середины сторон рамки в зоне почти всегда)
        if have_ad and v["inside"] >= a.ad_frames and out_run < a.ad_leave_sec:
            gaps = int(np.sum(np.diff(fr) > a.ad_gap * fps_out))
            spread = max(float(np.std(fx)), float(np.std(fy))) / max(float(np.median(hh)), 1.0)
            cand[tid] = {"med": np.median(bx, 0), "t0": int(fr[0]), "t1": int(fr[-1]), "gaps": gaps, "spread": spread,
                         "span": span}
    # --- реклама: причина
    for t, c in cand.items():
        v = info[t]
        twins = [u for u, d in cand.items() if u != t and iou(c["med"], d["med"]) >= 0.5 and (d["t1"] < c["t0"] or c["t1"] < d["t0"])]
        if c["gaps"] >= a.ad_blinks or twins:
            v.update(cat="ad_blink", why=f"пропаданий {c['gaps']}, других треков на этом месте {len(twins)}")
        elif c["span"] >= a.ad_static_sec and c["spread"] < a.ad_static_std:
            v.update(cat="ad_static", why=f"{c['span']:.0f} с почти не двигается (разброс {c['spread']:.3f} роста)")
        else:
            v.update(cat="ad_inside", why=f"середины сторон рамки внутри зоны в {v['inside']:.0%} кадров, трек {c['span']:.1f} с")
    # --- остальные правила по порядку
    for t, v in info.items():
        if t not in series or v["cat"].startswith("ad"):
            continue
        if v["_head_in"]:
            if v["exits"]:
                v.update(cat="exit", why=f"начался внутри автобуса, закончился вне ({v['in_bus']:.0%} кадров в автобусе)")
            else:
                v.update(cat="inbus", why=f"начался и закончился внутри автобуса ({v['in_bus']:.0%} кадров)")
        elif v["_span"] < a.min_track:
            if v["boards"]:
                v.update(cat="fast", why=f"короткий ({v['_span']:.1f} с), но зашёл в автобус")
            elif v["sk"] == "middle" and v["ek"] == "middle":
                v.update(cat="frag", why=f"{v['_span']:.1f} с, начался и кончился посреди кадра — обрывок (перекрытие/мигание)")
            else:
                v.update(cat="short", why=f"{v['_span']:.1f} с < --min-track {a.min_track:g}")
        elif v["sec"] >= a.min_dwell and v["stand_share"] >= a.stand_share:
            v.update(cat="wait", why=f"{v['sec']:.0f} с в кадре, стоит {v['stand_share']:.0%}")
        elif v["boards"]:
            v.update(cat="fast", why=f"зашёл в автобус, в кадре {v['sec']:.1f} с, стоит {v['stand_share']:.0%}")
        elif v["sk"] == "middle" and v["ek"] == "middle" and v["sec"] < a.min_dwell:
            v.update(cat="frag", why=f"{v['sec']:.1f} с, начался и кончился посреди кадра — обрывок (перекрытие/мигание)")
        else:
            v.update(cat="pass", why=f"в кадре {v['sec']:.1f} с, стоит {v['stand_share']:.0%}")
        if v["left_zone"]:
            v["why"] += " (был в зоне рекламы, вышел из неё — человек)"
        v["start_kind"] = ("вышел из автобуса" if v["exits"] else "был до начала видео" if v["sk"] == "video"
                           else {"edge": "пришёл с края кадра", "bus": "от автобуса", "middle": "появился посреди кадра"}[v["sk"]])
        v["end_kind"] = ("сел в автобус" if v["boards"] else "остался до конца видео" if v["ek"] == "video"
                         else {"edge": "ушёл за край кадра", "bus": "ушёл к автобусу", "middle": "пропал посреди кадра"}[v["ek"]])
    return info


# ---------------------------------------------------------------- превью
def load_font(size):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for fp in FONT_PATHS:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:  # noqa: BLE001
        return None


def draw_zones(img, zones, alpha=0.22):
    import cv2
    if zones is None:
        return img
    layer = img.copy()
    for kind, col in (("ad", (60, 60, 230)),):
        for p in zones[kind]:
            cv2.fillPoly(layer, [p.astype(np.int32)], col)
    img = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)
    for kind, col in (("ad", (60, 60, 230)),):
        for p in zones[kind]:
            cv2.polylines(img, [p.astype(np.int32)], True, col, 2, cv2.LINE_AA)
    return img


def big_id(img, text, cx, cy, h, col):
    """Крупный номер в центре рамки: чёрная обводка + цвет."""
    import cv2
    scale = float(np.clip(h / 110.0, 0.9, 3.5))
    th = max(2, int(scale * 2))
    (w, hh), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, th)
    org = (int(cx - w / 2), int(cy + hh / 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, col, th, cv2.LINE_AA)


def write_preview(video, rows_by_frame, zones, info, in_zone, waiting, out_path, a, fps_out, start, H):
    import cv2
    from PIL import Image, ImageDraw
    scale = H / 1080.0
    f_big, f_small = load_font(max(16, int(40 * scale))), load_font(max(11, int(24 * scale)))
    lo = int(a.preview_start * 60 * fps_out)
    hi = lo + int(a.preview_len * 60 * fps_out) if a.preview_len > 0 else 10 ** 12
    vw, raw = None, out_path.with_suffix(".raw.mp4")
    for idx, frame in iter_frames(video, a.fps, a.limit):
        if idx is None:
            break
        if idx < lo:
            continue
        if idx >= hi:
            break
        img = draw_zones(frame.copy(), zones)
        for (tid, x1, y1, x2, y2, c, label) in rows_by_frame.get(idx, ()):
            if c < a.draw_conf:
                continue
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            if label == "bus":
                cv2.rectangle(img, p1, p2, (235, 140, 30), 3)
                continue
            cat = info[tid]["cat"] if tid in info else "far"
            if cat == "wait":
                col, th = (80, 200, 90), 3
            elif cat == "fast":
                col, th = (230, 80, 200), 3
            elif cat == "exit":
                col, th = (200, 200, 40), 3
            elif cat.startswith("ad"):
                col, th = (60, 60, 230), 1
            else:
                col, th = (150, 150, 150), 1
            cv2.rectangle(img, p1, p2, col, th)
            if a.preview_ids and cat not in COUNTED:
                cv2.putText(img, str(tid), (p1[0] + 2, p1[1] + int(16 * scale + 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55 * scale + 0.25, col, 2, cv2.LINE_AA)
            if cat in COUNTED:
                big_id(img, str(tid), (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1, col)
        t = start + timedelta(seconds=idx / fps_out)
        pw, ph = int(430 * scale), int(106 * scale)
        sub = img[20:20 + ph, 20:20 + pw]
        img[20:20 + ph, 20:20 + pw] = cv2.addWeighted(np.zeros_like(sub), 0.6, sub, 0.4, 0)
        if f_big is not None:
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(pil)
            dr.text((20 + int(14 * scale), 20 + int(4 * scale)), f"Ждут: {waiting[idx]}   в кадре: {in_zone[idx]}",
                    font=f_big, fill=(255, 255, 255))
            dr.text((20 + int(14 * scale), 20 + int(66 * scale)), f"{t:%d.%m.%Y  %H:%M:%S}", font=f_small, fill=(200, 200, 200))
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        else:
            cv2.putText(img, f"waiting {waiting[idx]}  in frame {in_zone[idx]}", (34, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9 * scale, (255, 255, 255), 2, cv2.LINE_AA)
        if vw is None:
            vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), max(a.preview_fps, 1), (img.shape[1], img.shape[0]))
        vw.write(img)
    if vw is None:
        return
    vw.release()
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "22", "-movflags", "+faststart", str(out_path)], check=True)
        raw.unlink()
    except Exception:  # noqa: BLE001
        print(f"  превью осталось несжатым: {raw.name}")


# ---------------------------------------------------------------- один ролик
def process(video: Path, out_root: Path, a, model):
    import cv2
    print(f"\n=== {video.name} ===")
    d = out_root / video.stem
    d.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    s_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    fps_out = s_fps / max(1, int(round(s_fps / a.fps)))
    camera = a.camera or camera_of(video.stem)
    start, have_date = video_start(video.stem, a.start)
    if not have_date:
        print("  в имени нет даты и времени — считаю от 01.01.2000 00:00 (задайте --start \"12.11.2026 07:30\")")

    tracker, zones, zkey, emb = None, None, None, None
    rows, n_fr, wh, first_frame, H0 = [], 0, (0, 0), None, 1080.0
    t0 = time.time()
    for idx, frame in iter_frames(video, a.fps, a.limit):
        if idx is None:
            src_fps, step, _ = frame
            break
        n_fr = idx + 1
        if first_frame is None:
            first_frame = frame.copy()
            wh = (frame.shape[1], frame.shape[0])
            H0 = float(wh[1])
            tracker = BotReid(a, fps_out)
            embedder = Embedder(a.link_emb, a.device) if a.link and a.link_emb != "tracker" else None
            emb = EmbStore(a.link_k) if a.link and (embedder is not None or tracker.can_capture) else None
            if a.link and emb is None:
                print("  ! склейка по внешности недоступна: трекер без внешнего Re-ID (--reid-model auto?) — склейки не будет")
            if a.zones:
                zones, zkey = load_zones(a.zones, camera, wh, a.zones_key, video.stem)
            if zones is None:
                print(f"  ! в {a.zones} нет зон для «{camera}» (видео «{video.stem}»): реклама НЕ отсеивается. Задайте --zones-key")
            else:
                print(f"  зоны для «{zkey}»: {len(zones['ad'])}")
        r = model.predict(frame, classes=a.class_ids, conf=a.conf, iou=a.iou, imgsz=a.imgsz, device=a.device,
                          verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            xyxy = np.zeros((0, 4), np.float32); cf = np.zeros(0, np.float32); cl = np.zeros(0, np.float32)
        else:
            xyxy, cf, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()
        is_p = np.array([a.label_of.get(int(k), "").strip().lower() in PERSON_LABELS for k in cl], bool)
        sub = np.flatnonzero(is_p)
        ids_sub = tracker.update(frame, xyxy[sub], cf[sub], cl[sub])     # трекаются ВСЕ люди, реклама тоже
        ids = [None] * len(cf)
        for j, i in enumerate(sub):
            ids[i] = ids_sub[j]
        if emb is not None:                  # чистый кадр: рамка не обрезана краем и не перекрыта другим человеком
            pend = []
            for j, i in enumerate(sub):
                f_ = tracker.last_feats[j]
                if embedder is not None:
                    f_ = True            # вектор посчитаем ниже по вырезке
                if f_ is None or ids[i] is None or cf[i] < a.count_conf:
                    continue
                x1, y1, x2, y2 = (float(v) for v in xyxy[i])
                area = (x2 - x1) * (y2 - y1)
                if area < a.min_area:
                    continue
                clean = not (x1 <= 2 or y1 <= 2 or x2 >= wh[0] - 3 or y2 >= wh[1] - 3)
                for i2 in sub:
                    if i2 == i or cf[i2] < a.count_conf or not clean:
                        continue
                    iw = min(x2, float(xyxy[i2][2])) - max(x1, float(xyxy[i2][0]))
                    ih = min(y2, float(xyxy[i2][3])) - max(y1, float(xyxy[i2][1]))
                    if iw > 0 and ih > 0 and iw * ih / area >= a.link_occl:
                        clean = False
                if embedder is not None:
                    if clean:
                        c_ = frame[max(int(y1), 0):int(y2), max(int(x1), 0):int(x2)]
                        if c_.size:
                            pend.append((ids[i], c_))
                    continue
                emb.add(ids[i], f_, clean, idx)
            if embedder is not None and pend:
                for (t_, _), v_ in zip(pend, embedder([c_ for _, c_ in pend])):
                    emb.add(t_, v_, True, idx)
        have_ad = zones is not None and bool(zones["ad"])
        for i in range(len(cf)):
            lab = a.label_of.get(int(cl[i]), str(int(cl[i])))
            ins = 0.0
            if is_p[i] and have_ad and cf[i] >= a.count_conf and box_in_zones(zones["ad"], xyxy[i], a.ad_tol):
                ins = 1.0        # середины всех сторон рамки внутри зоны
            rows.append((idx, ids[i], *map(float, xyxy[i]), float(cf[i]), lab, "stop" if is_p[i] else "", ins))
        if n_fr % 200 == 0:
            print(f"    {n_fr} кадров, {n_fr / max(time.time() - t0, 1e-6):.1f} кадр/с")
    if not n_fr:
        print("  кадров нет, пропускаю")
        return
    H = wh[1]
    have_ad = zones is not None and bool(zones["ad"])

    # ---- склейка обрывков одного человека: по месту и времени, затем по внешности
    chains, link_note, pairs_all = {}, [], []
    n_before = len({r[1] for r in rows if r[1] is not None and r[7] != "bus"})
    store = emb if emb is not None else EmbStore(a.link_k)
    if a.dump_emb:                                      # данные для подбора склейки без повторного прогона модели
        np.savez_compressed(d / "embeddings.npz",
                            tid=np.array([t for t, e in store.d.items() for _ in e["g"]], np.int32),
                            frame=np.array([x[0] for e in store.d.values() for x in e["g"]], np.int32),
                            clean=np.array([x[2] for e in store.d.values() for x in e["g"]], bool),
                            vec=np.array([x[1] for e in store.d.values() for x in e["g"]], np.float16))
        with (d / "detections_pre.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "label", "zone", "inside"])
            w.writerows(rows)
    if a.link_mode == "global":
        if a.link or True:
            rows, chains, p1, n1 = link_global(rows, store if emb is not None else None, a, fps_out, wh, n_fr)
            pairs_all += p1
            link_note += n1
    else:
        if a.stitch:
            rows, chains, p1, n1 = stitch_tracks(rows, store, a, fps_out, wh, n_fr)
            pairs_all += p1
            link_note += n1
        if emb is not None:
            rows, chains2, p2, n2 = link_tracks(rows, emb, a, fps_out)
            pairs_all += p2
            link_note += n2
            for root2, lst in chains2.items():                 # расширяем кластеры тем, что склеено по месту
                full = []
                for t in lst:
                    full += chains.pop(t, [t])
                chains[root2] = sorted(full)
    if a.link_mode == "global" or a.stitch or emb is not None:
        with (d / "links.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["трек A (раньше)", "трек B (позже)", "пропуск, с", "сходство", "расстояние (рост) / —", "решение"])
            for ta, tb, gs, sim, dist, why in pairs_all:
                w.writerow([ta, tb, "" if tb == "" else round(gs, 1), "" if tb == "" else round(sim, 3),
                            "" if tb == "" else round(dist, 2), why])
        n_after = len({r[1] for r in rows if r[1] is not None and r[7] != "bus"})
        link_note.insert(0, f"склейка (место + внешность): треков было {n_before}, стало {n_after}; склеено {n_before - n_after}")
        print("\n".join("  " + x for x in link_note))
    frag = {k: "+".join(str(x) for x in v) for k, v in chains.items()}

    # ---- правила по трекам
    info = classify_tracks(rows, a, fps_out, n_fr, have_ad, wh)
    cats = Counter(v["cat"] for v in info.values())
    counted = {t: v for t, v in info.items() if v["cat"] in COUNTED}
    real = ("wait", "fast", "exit", "pass")

    def clock(fr):
        return start + timedelta(seconds=fr / fps_out)

    in_zone, waiting = [0] * n_fr, [0] * n_fr
    by_frame = defaultdict(list)
    for (fr, tid, x1, y1, x2, y2, c, lab, zn, ins) in rows:
        by_frame[fr].append((tid, x1, y1, x2, y2, c, lab))
        if tid is not None and tid in info and c >= a.count_conf and (x2 - x1) * (y2 - y1) >= a.min_area:
            if info[tid]["cat"] == "wait":
                waiting[fr] += 1
            if info[tid]["cat"] in real:
                in_zone[fr] += 1

    # ---- визиты (считаемые)
    with (d / "visits.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["камера", "номер", "класс", "с", "по", "секунд в кадре", "доля стоит", "площадь рамки (медиана, пикс)",
                    "откуда", "чем закончилось", "причина", "склеено из треков"])
        for t, v in sorted(counted.items(), key=lambda kv: kv[1]["first"]):
            w.writerow([camera, t, CAT_RU[v["cat"]], f"{clock(v['first']):%d.%m.%Y %H:%M:%S}", f"{clock(v['last']):%d.%m.%Y %H:%M:%S}",
                        round(v["sec"], 1), round(v["stand_share"], 2), int(v["area"]), v["start_kind"], v["end_kind"], v["why"], frag.get(t, "")])

    # ---- по 15 минутам — из визитов, и итог по всему видео
    iv = defaultdict(lambda: {"z": [], "w": [], "arr": 0, "fast": 0, "exit": 0, "board": 0, "left": 0, "lost": 0})
    for i in range(n_fr):
        k = floor15(clock(i))
        iv[k]["z"].append(in_zone[i]); iv[k]["w"].append(waiting[i])
    for t, v in counted.items():
        if v["cat"] == "wait":
            if not v["from_start"]:
                iv[floor15(clock(v["first"]))]["arr"] += 1
            if not v["boards"] and v["ek"] != "video":
                iv[floor15(clock(v["last"]))]["lost" if v["ek"] == "middle" else "left"] += 1
        if v["cat"] == "fast":
            iv[floor15(clock(v["first"]))]["fast"] += 1
        if v["cat"] == "exit":
            iv[floor15(clock(v["first"]))]["exit"] += 1
        if v["cat"] in ("wait", "fast") and v["boards"]:
            iv[floor15(clock(v["last"]))]["board"] += 1
    with (d / "occupancy.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["камера", "начало", "кадров", "в кадре среднее", "в кадре медиана", "в кадре макс", "ждут среднее",
                    "ждут медиана", "ждут макс", "пришли ждать", "сели сразу", "вышли из автобуса", "сели в автобус (всего)",
                    "ушли (край кадра / к автобусу)", "пропали посреди кадра", "в отчёт"])
        for k in sorted(iv):
            z, ww = iv[k]["z"], iv[k]["w"]
            w.writerow([camera, f"{k:%d.%m.%Y %H:%M}", len(z), round(statistics.mean(z), 2), statistics.median(z), max(z),
                        round(statistics.mean(ww), 2), statistics.median(ww), max(ww), iv[k]["arr"], iv[k]["fast"], iv[k]["exit"],
                        iv[k]["board"], iv[k]["left"], iv[k]["lost"], "да" if len(z) >= a.min_frames else "мало кадров"])
        tot = lambda key: sum(v[key] for v in iv.values())  # noqa: E731
        w.writerow([camera, "ВСЕГО", n_fr, round(statistics.mean(in_zone), 2), statistics.median(in_zone), max(in_zone),
                    round(statistics.mean(waiting), 2), statistics.median(waiting), max(waiting), tot("arr"), tot("fast"),
                    tot("exit"), tot("board"), tot("left"), tot("lost"), ""])

    # ---- все треки
    with (d / "tracks_zone.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["track_id", "первый кадр", "последний кадр", "кадров", "секунд в кадре", "доля стоит", "скорость медиана (рост/с)",
                    "площадь рамки (медиана, пикс)", "доля кадров внутри зоны", "доля в автобусе", "категория", "откуда",
                    "чем закончилось", "причина", "склеено из треков"])
        nz = lambda x: "" if x != x else round(x, 2)  # noqa: E731
        for t, v in sorted(info.items()):
            w.writerow([t, "" if v["first"] is None else v["first"], "" if v["last"] is None else v["last"], v["frames"],
                        round(v["sec"], 1), round(v["stand_share"], 2), nz(v["speed"]), int(v["area"]), round(v["inside"], 2),
                        round(v["in_bus"], 2), CAT_RU[v["cat"]], v["start_kind"], v["end_kind"], v["why"], frag.get(t, "")])

    # ---- detections_raw.csv (формат 07 + поля)
    with (d / "detections_raw.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "label", "zone", "inside", "category"])
        for (fr, tid, x1, y1, x2, y2, c, lab, zn, ins) in rows:
            cat = info[tid]["cat"] if tid in info else ""
            if lab in {*PERSON_LABELS}:
                lab = "person" if cat in COUNTED else ("ad" if cat.startswith("ad") else "person_out")
            w.writerow([fr, "" if tid is None else tid, x1, y1, x2, y2, c, lab, zn, ins, CAT_RU.get(cat, "")])
    (d / "report.json").write_text(json.dumps({
        "video": video.name, "frames": n_fr, "src_fps": round(src_fps, 2), "step": step, "fps_out": round(src_fps / step, 3),
        "width": wh[0], "height": wh[1], "detections": len(rows), "conf": a.conf, "imgsz": a.imgsz, "track": True,
        "tracker": "botsort+reid" if a.reid_model else "botsort", "reid_model": a.reid_model, "weights": str(a.weights), "camera": camera, "zones_key": zkey,
        "params": {k: getattr(a, k) for k in ("min_area", "min_track", "ad_frames", "ad_tol", "ad_static_sec", "ad_static_std",
                                              "ad_leave_sec", "ad_gap", "ad_blinks", "min_dwell", "walk_speed", "stand_share", "bus_overlap",
                                              "in_bus_overlap", "bus_edge_sec", "edge_sec", "count_conf")}},
        ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- проверка зон и сводка по всему видео
    cv2.imwrite(str(d / "zones_check.jpg"), draw_zones(first_frame, zones))
    waits = [v for v in counted.values() if v["cat"] == "wait"]
    lines = [f"видео: {video.name}", f"камера: {camera}; зоны: {'нет' if zones is None else zkey}",
             f"кадров {n_fr} ({n_fr / fps_out / 60:.1f} мин, {fps_out:.2f} кадр/с); треков с номером: {len(info)}"]
    lines.extend(link_note)
    for k in ("far", "ad_static", "ad_blink", "ad_inside", "inbus", "short", "frag", "pass", "exit", "fast", "wait"):
        lines.append(f"  {CAT_RU[k]:22s} {cats.get(k, 0)}")
    if waits:
        secs = [v["sec"] for v in waits]
        lines.append(f"ждали {len(waits)}: время в кадре среднее {statistics.mean(secs):.0f} с, медиана {statistics.median(secs):.0f} с, "
                     f"максимум {max(secs):.0f} с")
        lines.append(f"  из них: сели в автобус {sum(v['boards'] for v in waits)}, ушли за край/к автобусу "
                     f"{sum((not v['boards']) and v['ek'] in ('edge', 'bus') for v in waits)}, пропали посреди кадра "
                     f"{sum((not v['boards']) and v['ek'] == 'middle' for v in waits)}, остались до конца видео "
                     f"{sum((not v['boards']) and v['ek'] == 'video' for v in waits)}, были до начала видео {sum(v['sk'] == 'video' for v in waits)}")
    lines.append(f"ждут одновременно: в среднем {statistics.mean(waiting):.2f} чел., максимум {max(waiting)}")
    hs = [(r_[4] - r_[2]) * (r_[5] - r_[3]) for r_ in rows if r_[1] is not None and r_[7] != "bus" and r_[6] >= a.count_conf]
    sps = [v["speed"] for v in info.values() if v["speed"] == v["speed"]]
    ins_ = [v["inside"] for v in info.values() if v["frames"]]
    for name, arr, thr in (("площадь рамок, пикс", hs, f"--min-area {a.min_area:g}"),
                           ("скорость ног, рост/с", sps, f"--walk-speed {a.walk_speed:g}"),
                           ("доля кадров трека внутри зоны", ins_, f"--ad-frames {a.ad_frames:g}")):
        if arr:
            q = np.percentile(arr, [10, 50, 90])
            lines.append(f"{name}: 10%={q[0]:.2f} медиана={q[1]:.2f} 90%={q[2]:.2f}; порог {thr}")
    (d / "zone_stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join("  " + s for s in lines))
    if not a.no_preview:
        write_preview(video, by_frame, zones, info, in_zone, waiting, d / "preview.mp4", a, fps_out, start, H)
        print(f"  превью: {d / 'preview.mp4'}")
    print(f"  готово: {d}")


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("обязательное")
    g.add_argument("--input", required=True, help="видео или папка с видео")
    g.add_argument("--out", required=True)
    g.add_argument("--zones", default=None, help="zones.json из zone_editor.html")
    g.add_argument("--weights", default="yolo11l.pt")
    g.add_argument("--zones-key", default=None, help="ключ записи в zones.json (по умолчанию: камера, имя видео или единственная запись)")
    g.add_argument("--camera", default=None, help="имя камеры для поиска зон (по умолчанию из имени видео)")
    g.add_argument("--start", default=None, help="время начала, если его нет в имени видео: \"12.11.2026 07:30\"")
    g = ap.add_argument_group("детектор (как у 07)")
    g.add_argument("--fps", type=float, default=8.0)
    g.add_argument("--conf", type=float, default=0.05)
    g.add_argument("--iou", type=float, default=0.7)
    g.add_argument("--imgsz", type=int, default=960)
    g.add_argument("--classes", default="0,5")
    g.add_argument("--labels", default=None)
    g.add_argument("--device", default="0")
    g.add_argument("--limit", type=int, default=0, help="только первые N кадров")
    g = ap.add_argument_group("трекер")
    g.add_argument("--reid-model", help="optional online BoT-SORT appearance model; offline embeddings use --link-emb")
    g.add_argument("--track-buffer", type=float, default=10.0)
    g.add_argument("--track-low", type=float, default=0.2)
    g.add_argument("--track-high", type=float, default=0.25)
    g.add_argument("--appearance-thresh", type=float, default=None)
    g.add_argument("--proximity-thresh", type=float, default=None)
    g.add_argument("--gmc", default="none", choices=["none", "sparseOptFlow", "orb", "sift", "ecc"])
    g = ap.add_argument_group("правила по трекам")
    g.add_argument("--count-conf", type=float, default=0.3, help="кадры трека с уверенностью ниже не берём")
    g.add_argument("--min-area", type=float, default=4000, help="1: площадь рамки в пикселях меньше этого — далеко, кадр не берём")
    g.add_argument("--ad-frames", type=float, default=0.7, help="2: реклама/отражение, если середины всех сторон рамки в зоне "
                   ">= этой доли кадров трека")
    g.add_argument("--ad-leave-sec", type=float, default=1.0, help="2: трек вне зоны столько секунд подряд = вышел из зоны = человек, не реклама")
    g.add_argument("--ad-tol", type=float, default=8.0, help="2: допуск в пикселях: точка чуть за границей зоны ещё считается внутри")
    g.add_argument("--in-bus-overlap", type=float, default=0.6, help="3: человек внутри автобуса, если там не меньше этой доли его площади")
    g.add_argument("--ad-static-sec", type=float, default=15.0, help="2: статичен минимум столько секунд")
    g.add_argument("--ad-static-std", type=float, default=0.03, help="2: разброс положения ног меньше этого (в ростах) = статичен")
    g.add_argument("--ad-gap", type=float, default=1.0, help="2: пропадание не короче стольких секунд считается морганием")
    g.add_argument("--ad-blinks", type=int, default=2, help="2: столько морганий в одном треке = реклама")
    g.add_argument("--min-track", type=float, default=3.0, help="3: трек короче стольких секунд не считается (кроме автобуса)")
    g.add_argument("--min-dwell", type=float, default=10.0, help="5: секунд ногами в зоне остановки суммарно, чтобы «ждал»")
    g.add_argument("--walk-speed", type=float, default=0.4, help="быстрее (ростов рамки в секунду) — идёт, а не стоит")
    g.add_argument("--stand-share", type=float, default=0.5, help="доля времени в зоне, когда человек стоит, чтобы «ждал»")
    g.add_argument("--bus-overlap", type=float, default=0.3, help="3: человек вне автобуса, если в рамке автобуса меньше этой доли его площади")
    g.add_argument("--bus-edge-sec", type=float, default=1.0, help="3: начало и конец трека — первые и последние столько секунд")
    g.add_argument("--edge-sec", type=float, default=2.0, help="трек в первые/последние столько секунд видео — «был до начала»/«остался до конца»")
    g.add_argument("--min-frames", type=int, default=60, help="15-минутка идёт в отчёт, если в ней >= кадров")
    g = ap.add_argument_group("склейка треков по месту и по внешности (Re-ID)")
    g.add_argument("--link-mode", choices=["global", "legacy"], default="global",
                   help="global: цепочки треков глобальным назначением (место + время + размер + внешность); legacy: прежние склейка по месту и кластеризация")
    g.add_argument("--link-u", type=float, default=1.2, help="global: связь берётся, если цена меньше (цена ~ расстояние в ростах + штрафы)")
    g.add_argument("--link-wt", type=float, default=0.003, help="global: штраф за секунду пропуска")
    g.add_argument("--link-ws", type=float, default=0.3, help="global: штраф за разницу высоты рамок (логарифм отношения)")
    g.add_argument("--link-wa", type=float, default=1.0, help="global: вклад внешности в цену, максимум ±этого (0 = внешность не используется)")
    g.add_argument("--link-llr-clip", type=float, default=3.0, help="global: ограничение отношения правдоподобия внешности")
    g.add_argument("--link-conf-dist", type=float, default=0.3, help="global: «надёжная пара» для оценки внешности — ближе стольких ростов")
    g.add_argument("--link-conf-gap", type=float, default=15.0, help="global: и пропуск не больше стольких секунд")
    g.add_argument("--link-min-frames", type=int, default=2, help="global: треки короче стольких кадров в цепочки не берём")
    g.add_argument("--link-u-orphan", type=float, default=4.0, help="global: порог цены для трека, возникшего НЕ у входа (посреди кадра/у края без движения): человек не берётся из ниоткуда")
    g.add_argument("--entry-sec", type=float, default=10.0, help="global: за сколько секунд трек у края должен сместиться, чтобы считаться приходом")
    g.add_argument("--entry-move", type=float, default=0.6, help="global: на сколько ростов он должен сместиться")
    g.add_argument("--link-emb", default="hsv+dinov2",
                   help="эмбеддинги для склейки: hsv+dinov2 (по умолчанию, лучшие на вашей камере), hsv, dinov2 или tracker (yolo-reid трекера, слабые)")
    g.add_argument("--link-keep-ad", action="store_true", help="global: треки-отражения (в красной зоне) тоже склеивать (по умолчанию НЕ склеиваем: иначе отражение приклеивается к человеку)")
    g.add_argument("--link-occl-relax", type=float, default=0.5, help="global: во сколько раз ослабить штраф расстояния, если трек оборвался под перекрытием")
    g.add_argument("--dump-emb", action="store_true", help="сохранить embeddings.npz и detections_pre.csv (до склейки) для подбора склейки")
    g.add_argument("--no-stitch", action="store_true", help="не склеивать обрывки по месту и времени")
    g.add_argument("--stitch-gap", type=float, default=5.0, help="склейка по месту: B начался не позже стольких секунд после конца A")
    g.add_argument("--stitch-dist", type=float, default=0.33, help="склейка по месту: ноги в пределах стольких ростов")
    g.add_argument("--stitch-veto", type=float, default=0.3, help="склейка по месту: не склеивать, если сходство внешности (где есть) ниже")
    g.add_argument("--edge-px", type=float, default=15.0, help="рамка ближе стольких пикселей к границе кадра = «у края кадра»")
    g.add_argument("--no-link", action="store_true", help="не склеивать обрывки треков одного человека")
    g.add_argument("--link-sim", type=float, default=None, help="порог сходства (косинус) вручную; по умолчанию оценивается по видео (разные люди — одновременные треки)")
    g.add_argument("--link-slack", type=float, default=0.0, help="сдвинуть найденный порог вниз на столько (склеивать охотнее)")
    g.add_argument("--link-pos-pct", type=float, default=10.0, help="для оценки порога: процентиль сходства обрывков подряд (смена номера на месте)")
    g.add_argument("--link-neg-pct", type=float, default=95.0, help="для оценки порога: процентиль сходства «разных людей» (одновременных треков)")
    g.add_argument("--link-neg-gap", type=float, default=0.05, help="порог = этот процентиль + столько")
    g.add_argument("--link-gap", type=float, default=120.0, help="максимальный пропуск между обрывками, с")
    g.add_argument("--link-hidden", type=float, default=15.0, help="пропуск до стольких секунд — перекрытие: B начался рядом с концом A (допуск растёт со временем); дольше — не проверяем место")
    g.add_argument("--link-dist0", type=float, default=0.7, help="допустимое расстояние между концом A и началом B, в ростах, при нулевом пропуске")
    g.add_argument("--link-speed", type=float, default=1.5, help="плюс столько ростов в секунду пропуска")
    g.add_argument("--link-margin", type=float, default=0.03, help="лучший кандидат должен быть похожее второго минимум на столько (иначе не склеиваем)")
    g.add_argument("--link-overlap-sec", type=float, default=1.0, help="треки могут пересекаться по времени не дольше (дубль одного человека)")
    g.add_argument("--link-k", type=int, default=12, help="размер галереи эмбеддингов на трек — до 2k кадров, равномерно по времени")
    g.add_argument("--link-min-feats", type=int, default=2, help="меньше стольких чистых кадров с эмбеддингом — берём все кадры, но порог строже на --link-dirty-penalty")
    g.add_argument("--link-dirty-penalty", type=float, default=0.05, help="надбавка к порогу, если эмбеддинги взяты с нечистых кадров (у края, за другим человеком)")
    g.add_argument("--link-explain", action="append", metavar="A,B", help="напечатать, почему треки A и B склеены или нет (можно несколько раз)")
    g.add_argument("--link-occl", type=float, default=0.25, help="кадр без эмбеддинга, если другой человек закрывает столько его рамки")
    g = ap.add_argument_group("вывод")
    g.add_argument("--draw-conf", type=float, default=0.3)
    g.add_argument("--preview-fps", type=float, default=8.0)
    g.add_argument("--preview-start", type=float, default=0, help="с какой минуты видео начать превью")
    g.add_argument("--preview-len", type=float, default=0, help="сколько минут превью (0 = всё)")
    g.add_argument("--no-preview", action="store_true")
    g.add_argument("--preview-ids", action="store_true", help="на превью подписывать номера и у остальных треков (искать пары для --link-explain)")
    for f_ in ("--track", "--no-frames", "--force"):
        g.add_argument(f_, action="store_true", help="(для совместимости с 07, ничего не делает)")
    g.add_argument("--tracker", default=None, help="(для совместимости с 07: здесь всегда BoT-SORT + Re-ID)")
    a = ap.parse_args()
    a.link = not a.no_link
    a.stitch = not a.no_stitch

    a.class_ids = [int(x) for x in a.classes.split(",") if x.strip()]
    lbls = ([x.strip() for x in a.labels.split(",")] if a.labels
            else [COCO_DEFAULT_LABELS.get(c, str(c)) for c in a.class_ids])
    if len(lbls) != len(a.class_ids):
        print(f"--labels: {len(lbls)} имён на {len(a.class_ids)} классов — должно совпадать")
        return 1
    a.label_of = dict(zip(a.class_ids, lbls))
    if a.zones and not Path(a.zones).expanduser().exists():
        print(f"нет файла зон: {a.zones}")
        return 1
    a.zones = Path(a.zones).expanduser() if a.zones else None
    src = Path(a.input).expanduser().resolve()
    out_root = Path(a.out).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    videos = [src] if src.is_file() else sorted(
        p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT and out_root not in p.parents)
    if not videos:
        print(f"видео не найдено в {src}")
        return 1
    from ultralytics import YOLO
    model = YOLO(a.weights)
    print(f"видео к обработке: {len(videos)}; детектор {a.weights}")
    for n, v in enumerate(videos, 1):
        print(f"\n[{n}/{len(videos)}]", end="")
        try:
            process(v, out_root, a, model)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"  ОШИБКА на {v.name}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
